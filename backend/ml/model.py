"""Temporal LSTM classifier for dynamic sign sequences."""

from __future__ import annotations

from typing import Any

from .landmarks import FEATURE_DIM, SEQ_LEN


def build_model(
    seq_len: int = SEQ_LEN,
    feature_dim: int = FEATURE_DIM,
    num_classes: int = 2,
    learning_rate: float = 0.001,
) -> Any:
    """Build and compile the Keras LSTM classifier.

    TensorFlow is imported lazily so that non-ML API routes and unit tests can
    use the rest of the backend without paying the TensorFlow import cost.
    """
    if num_classes < 2:
        raise ValueError("The classifier needs at least two classes.")
    import tensorflow as tf
    from tensorflow import keras

    if num_classes >= 50:
        L = keras.layers
        # The public source has no face landmarks. Drop those channels inside
        # the saved network so inference has exactly the same input projection.
        model = keras.Sequential([
            keras.Input((seq_len, feature_dim)),
            L.Permute((2, 1)), L.Cropping1D((0, 28)), L.Permute((2, 1)),
            L.Conv1D(128, 3, padding="same", use_bias=False), L.BatchNormalization(), L.Activation("relu"),
            L.SpatialDropout1D(.15),
            L.Conv1D(160, 3, strides=2, padding="same", use_bias=False), L.BatchNormalization(), L.Activation("relu"),
            L.SpatialDropout1D(.15),
            L.LSTM(160), L.BatchNormalization(), L.Dropout(.3),
            L.Dense(num_classes, activation="softmax"),
        ], name="signvoice_temporal_lstm")
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    model = keras.Sequential(
        [
            keras.Input(shape=(seq_len, feature_dim), name="landmark_sequence"),
            keras.layers.Masking(mask_value=0.0, name="mask_missing_frames"),
            keras.layers.LSTM(128, return_sequences=True, dropout=0.2, name="lstm_encoder_1"),
            keras.layers.Dropout(0.3, name="dropout_1"),
            keras.layers.LSTM(64, dropout=0.2, name="lstm_encoder_2"),
            keras.layers.Dropout(0.3, name="dropout_2"),
            keras.layers.Dense(64, activation="relu", name="dense_features"),
            keras.layers.Dropout(0.2, name="dropout_3"),
            keras.layers.Dense(num_classes, activation="softmax", name="sign_probabilities"),
        ],
        name="signvoice_lstm",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow for repeatable runs on CPU."""
    import random

    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


__all__ = ["build_model", "set_global_seed"]
