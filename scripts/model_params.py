from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import tensorflow as tf
from tfkan.layers import DenseKAN

def inception_module(x, filters):
    """Inception module with 4 branches."""
    # Branch 1: 1x1 conv + 3x3 conv
    branch1 = tf.keras.layers.Conv2D(filters[0], (1, 1), padding='same', activation='relu')(x)
    branch1 = tf.keras.layers.Conv2D(filters[1], (3, 3), padding='same')(branch1)
    # Branch 2: 1x1 conv
    branch2 = tf.keras.layers.Conv2D(filters[2], (1, 1), padding='same')(x)
    # Branch 3: 3x3 max pool + 1x1 conv
    branch3 = tf.keras.layers.MaxPooling2D((3, 3), strides=(1, 1), padding='same')(x)
    branch3 = tf.keras.layers.Conv2D(filters[3], (1, 1), padding='same')(branch3)
    # Branch 4: 1x1 conv + 5x5 conv
    branch4 = tf.keras.layers.Conv2D(filters[4], (1, 1), padding='same', activation='relu')(x)
    branch4 = tf.keras.layers.Conv2D(filters[5], (5, 5), padding='same')(branch4)
    # Concatenate branches
    output = tf.keras.layers.Concatenate(axis=-1)([branch1, branch2, branch3, branch4])
    return output

def create_model(input_shape=(15, 20, 10), num_classes=5):
    inputs = tf.keras.layers.Input(shape=input_shape)  # (batch_size, 15, 20, 10)

    # Inception module 1
    x1 = inception_module(inputs, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 15, 20, 80)
    x2 = tf.keras.layers.ReLU()(x1)

    # Inception module 2
    x3 = inception_module(x2, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 15, 20, 80)
    x4 = tf.keras.layers.ReLU()(x3)

    # Inception module 3
    x5 = inception_module(x4, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 15, 20, 80)
    x6 = tf.keras.layers.Add()([x2, x5])  # residual
    x7 = tf.keras.layers.ReLU()(x6)
    # x7 = tf.keras.layers.Dropout(0.1)(x7)
    x7 = tf.keras.layers.MaxPooling2D((3, 1), padding='same')(x7)  # (batch_size, 5, 20, 80)

    # Inception module 4
    x8 = inception_module(x7, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 5, 20, 80)
    x9 = tf.keras.layers.ReLU()(x8)

    # Inception module 5
    x10 = inception_module(x9, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 5, 20, 80)
    x11 = tf.keras.layers.Add()([x7, x10])  # residual
    x12 = tf.keras.layers.ReLU()(x11)
    # x12 = tf.keras.layers.Dropout(0.1)(x12)
    x12 = tf.keras.layers.MaxPooling2D((5, 1), padding='valid')(x12)  # (batch_size, 1, 20, 80)

    # Inception module 6
    x13 = inception_module(x12, filters=[16, 16, 32, 16, 32, 16])  # (batch_size, 1, 20, 80)
    x14 = tf.keras.layers.BatchNormalization()(x13)  # (batch_size, 1, 20, 80)

    lstm_input = tf.keras.layers.Reshape((20, 80))(x14)  # (batch_size, 20, 80)

    # LSTM layers
    lstm_out = tf.keras.layers.LSTM(128, return_sequences=True)(lstm_input)  # (batch_size, 20, 128)
    lstm_out = tf.keras.layers.LSTM(64, return_sequences=False)(lstm_out)  # (batch_size, 64)
    lstm_out = tf.keras.layers.Dropout(0.5)(lstm_out)  # after sequence aggregation

    # Fully connected layers
    x16 = tf.keras.layers.Dense(128, activation='relu')(lstm_out)
    x16 = tf.keras.layers.Dropout(0.1)(x16)
    x16 = tf.keras.layers.Dense(64, activation='relu')(x16)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax')(x16)

    return tf.keras.Model(inputs=inputs, outputs=outputs)



# Example: create model and count parameters
# input_shape = (200, 16)  # assume seq_len=100, in_channels=16
input_shape = (15, 20, 16)
model = create_model(input_shape=input_shape)


# Method 1: use model.summary() for details
print("Model Summary:")
model.summary()
