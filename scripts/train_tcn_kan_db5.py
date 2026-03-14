from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import argparse
import io
from datetime import datetime
import tensorflow as tf
import numpy as np
import os
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, classification_report
from tcn import TCN
from tfkan.layers import DenseKAN

from emg_hgr.shared import *
from emg_hgr.train_utils import build_datasets, parse_subjects, make_confusion_matrix_callback

print("(window length, window stride) = ", (window_len, window_stride))


def create_tcn_model(input_shape, num_channels=[64, 64, 64, 64], kernel_size=8, dropout=0, num_classes=10):
    inputs = tf.keras.layers.Input(shape=input_shape)
    x = inputs
    for i, out_channels in enumerate(num_channels):
        dilation_size = 2 ** i
        in_channels = input_shape[-1] if i == 0 else num_channels[i - 1]
        conv1 = tf.keras.layers.Conv1D(
            filters=out_channels,
            kernel_size=kernel_size,
            strides=1,
            padding='causal',
            dilation_rate=dilation_size,
            activation='relu'
        )(x)
        conv1 = tf.keras.layers.ReLU()(conv1)
        conv1 = tf.keras.layers.Dropout(dropout)(conv1)
        conv2 = tf.keras.layers.Conv1D(
            filters=out_channels,
            kernel_size=kernel_size,
            strides=1,
            padding='causal',
            dilation_rate=dilation_size,
            activation=None
        )(conv1)
        conv2 = tf.keras.layers.ReLU()(conv2)
        conv2 = tf.keras.layers.Dropout(dropout)(conv2)
        if in_channels != out_channels:
            res = tf.keras.layers.Conv1D(
                filters=out_channels,
                kernel_size=1,
                strides=1,
                padding='same'
            )(x)
        else:
            res = x
        x = tf.keras.layers.Add()([conv2, res])
        x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    x = DenseKAN(16)(x)
    x = DenseKAN(num_classes)(x)
    outputs = tf.keras.layers.Softmax()(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


# Updated evaluation function
def evaluate_model(model, test_dataset):
    y_true = []
    y_pred = []

    # Collect predictions and ground truth labels
    for x_batch, y_batch in test_dataset:
        y_pred_batch = model.predict(x_batch, verbose=0)
        y_pred.extend(np.argmax(y_pred_batch, axis=1))
        y_true.extend(y_batch.numpy().flatten())

    # Compute basic metrics
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)

    # Compute per-class metrics
    precision_macro = precision_score(y_true, y_pred, average='macro')
    recall_macro = recall_score(y_true, y_pred, average='macro')
    f1_macro = f1_score(y_true, y_pred, average='macro')

    precision_weighted = precision_score(y_true, y_pred, average='weighted')
    recall_weighted = recall_score(y_true, y_pred, average='weighted')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')

    # Print detailed report
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Print confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    # Print summary metrics
    print("\nSummary Metrics:")
    print(f"Test accuracy: {test_accuracy:.4f}")
    print(f"Macro-averaged Precision: {precision_macro:.4f}")
    print(f"Macro-averaged Recall: {recall_macro:.4f}")
    print(f"Macro-averaged F1-score: {f1_macro:.4f}")
    print(f"Weighted-averaged Precision: {precision_weighted:.4f}")
    print(f"Weighted-averaged Recall: {recall_weighted:.4f}")
    print(f"Weighted-averaged F1-score: {f1_weighted:.4f}")

    # Check label distribution
    unique, counts = np.unique(y_true, return_counts=True)
    print("\nTrue label distribution:")
    print(dict(zip(unique, counts)))

    return {
        'accuracy': test_accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm.tolist()
    }


def main():
    parser = argparse.ArgumentParser(description="Train TCN+KAN on DB5.")
    parser.add_argument("--subjects", default="1-10", help="Subject range like '1-10' or list '1,2,3'")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--data-path", default=processed_db5_path)
    parser.add_argument("--load-existing-model", action="store_true")
    parser.add_argument("--existing-model-path", default=os.path.join(outputs_models_path, "20250322-200619", "final_model.keras"))
    args = parser.parse_args()

    subject_ids = parse_subjects(args.subjects)
    data_base_path = args.data_path

    # Log and model save paths
    log_dir = os.path.join(outputs_logs_path, "fit_continuous", datetime.now().strftime("%Y%m%d-%H%M%S"))
    model_save_dir = os.path.join(outputs_models_path, datetime.now().strftime("%Y%m%d-%H%M%S"))

    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir, histogram_freq=0, write_graph=True, write_images=False, update_freq='epoch', profile_batch=2
    )

    file_writer_cm = tf.summary.create_file_writer(os.path.join(log_dir, "confusion_matrix"))

    train_dataset, test_dataset = build_datasets(subject_ids, data_base_path, EMG_shape, args.batch_size, shuffle=True)

    for x_batch, y_batch in train_dataset.take(1):
        print("Batch X shape:", x_batch.shape)  # should be (batch_size, 150, 10)
        print("Batch y shape:", y_batch.shape)  # should be (batch_size, 1)

    if args.load_existing_model and os.path.exists(args.existing_model_path):
        print(f"Loading existing model from {args.existing_model_path}")
        model = tf.keras.models.load_model(args.existing_model_path)
    else:
        print("Creating new model")
        model = create_tcn_model(input_shape=EMG_shape, num_classes=predict_class)

    model.compile(
        loss='sparse_categorical_crossentropy',
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        metrics=['accuracy']
    )

    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(model_save_dir, "best_model.keras"),
        monitor='val_loss',
        save_best_only=True,
        save_weights_only=False,
        verbose=1
    )

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6),
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        make_confusion_matrix_callback(model, test_dataset, class_names, file_writer_cm),
        tensorboard_callback,
        checkpoint_callback
    ]

    history = model.fit(
        train_dataset,
        epochs=args.epochs,
        validation_data=test_dataset,
        callbacks=callbacks
    )

    final_model_path = os.path.join(model_save_dir, "final_model.keras")
    model.save(final_model_path)
    print(f"Final model saved to {final_model_path}")

    print("\nFinal model evaluation:")
    metrics = evaluate_model(model, test_dataset)


if __name__ == "__main__":
    main()
