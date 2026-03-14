import io
import re
from typing import Iterable, List, Sequence

import numpy as np
import tensorflow as tf
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix


def parse_subjects(value: str) -> List[int]:
    """Parse subject list from '1-27' or '1,2,3' format."""
    value = value.strip()
    if re.fullmatch(r"\d+-\d+", value):
        start, end = [int(x) for x in value.split("-")]
        if start > end:
            start, end = end, start
        return list(range(start, end + 1))
    if re.fullmatch(r"\d+(,\d+)*", value):
        return [int(x) for x in value.split(",") if x]
    raise ValueError("subjects must be like '1-27' or '1,2,3'")


def data_generator(subject_ids: Sequence[int], data_base_path: str, is_training: bool = True):
    for subject_id in subject_ids:
        subject_str = f"s{subject_id:02d}"
        if is_training:
            X_path = tf.io.gfile.join(data_base_path, f"{subject_str}_X_train.npy")
            y_path = tf.io.gfile.join(data_base_path, f"{subject_str}_y_train.npy")
        else:
            X_path = tf.io.gfile.join(data_base_path, f"{subject_str}_X_test.npy")
            y_path = tf.io.gfile.join(data_base_path, f"{subject_str}_y_test.npy")
        try:
            X = np.load(X_path)
            y = np.load(y_path)
            y = y.astype(np.int32).reshape(-1, 1)
            for i in range(len(X)):
                yield X[i], y[i]
        except FileNotFoundError:
            print(f"Warning: Files for subject {subject_str} not found, skipping...")
            continue


def build_datasets(subject_ids: Sequence[int], data_base_path: str, emg_shape, batch_size: int, shuffle: bool = True):
    train_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(subject_ids, data_base_path, is_training=True),
        output_types=(tf.float32, tf.int32),
        output_shapes=(emg_shape, (1,))
    )
    if shuffle:
        train_ds = train_ds.shuffle(buffer_size=2000)
    train_ds = train_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    test_ds = tf.data.Dataset.from_generator(
        lambda: data_generator(subject_ids, data_base_path, is_training=False),
        output_types=(tf.float32, tf.int32),
        output_shapes=(emg_shape, (1,))
    ).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    return train_ds, test_ds


def plot_confusion_matrix(cm, class_names):
    figure = plt.figure(figsize=(8, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    cm = np.nan_to_num(cm)
    thresh = cm.max() / 2.
    for i, j in np.ndindex(cm.shape):
        plt.text(j, i, format(cm[i, j], '.2f'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return figure


def plot_to_image(figure):
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    plt.close(figure)
    buf.seek(0)
    image = tf.image.decode_png(buf.getvalue(), channels=4)
    image = tf.expand_dims(image, 0)
    return image


def make_confusion_matrix_callback(model, test_dataset, class_names, file_writer_cm):
    def log_confusion_matrix(epoch, logs):
        y_true = []
        y_pred = []
        for x_batch, y_batch in test_dataset:
            y_pred_batch = model.predict(x_batch, verbose=0)
            y_pred.extend(np.argmax(y_pred_batch, axis=1))
            y_true.extend(y_batch.numpy().flatten())
        cm = confusion_matrix(y_true, y_pred)
        figure = plot_confusion_matrix(cm, class_names=class_names)
        cm_image = plot_to_image(figure)
        with file_writer_cm.as_default():
            tf.summary.image("Confusion Matrix", cm_image, step=epoch)

    return tf.keras.callbacks.LambdaCallback(on_epoch_end=log_confusion_matrix)
