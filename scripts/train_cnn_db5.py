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
from sklearn.metrics import confusion_matrix
from emg_hgr.shared import *
from emg_hgr.train_utils import build_datasets, parse_subjects, make_confusion_matrix_callback

print("(window length, window stride) = ", (window_len, window_stride))


def create_model(input_shape=(150, 10), num_classes=10, filters=64, kernel_size=3, dropout_rate=0.3):
    # Define the input layer
    inputs = tf.keras.layers.Input(shape=input_shape)  # (batch_size, 150, 10)
    # Initial input to the residual blocks
    x = inputs
    # Store the input for the residual connection (shortcut)
    shortcut = x
    # Residual block: 1D Conv -> ReLU -> Dropout, repeated 4 times
    for _ in range(4):
        # 1D Convolutional Layer
        x = tf.keras.layers.Conv1D(filters=filters, kernel_size=kernel_size, padding='same')(x)
        # ReLU Activation
        x = tf.keras.layers.ReLU()(x)
        # Dropout
        x = tf.keras.layers.Dropout(dropout_rate)(x)
    # Ensure the shortcut and x have the same dimensions for the addition
    if shortcut.shape[-1] != x.shape[-1]:
        shortcut = tf.keras.layers.Conv1D(filters=filters, kernel_size=1, padding='same')(shortcut)
    # Add the residual connection
    x = tf.keras.layers.Add()([shortcut, x])
    # Flatten the output to prepare for Dense layers
    x = tf.keras.layers.Flatten()(x)  # (batch_size, 150 * filters)
    # Fully connected layer with ReLU
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    # x = tf.keras.layers.Dropout(0.5)(x)
    x = tf.keras.layers.Dropout(0.5)(x)
    # Output layer with Softmax
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x)
    # Create the model
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def main():
    parser = argparse.ArgumentParser(description="Train CNN on DB5.")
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
        model = create_model(input_shape=EMG_shape, num_classes=predict_class)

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
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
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

    test_loss, test_accuracy = model.evaluate(test_dataset)
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
