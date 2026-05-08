"""
models/voice_cnn.py
────────────────────
CNN that takes tabular voice features OR Mel-spectrogram images
and outputs a 128-dim embedding + UPDRS regression.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOICE_EMBEDDING_DIM, CNN_IMAGE_SIZE, LEARNING_RATE


# ── Tabular branch (for pre-extracted UCI features) ──────────────────────
def build_voice_tabular_model(input_dim: int = 16,
                               embedding_dim: int = VOICE_EMBEDDING_DIM):
    """MLP that maps raw voice features → embedding + UPDRS score."""
    inp = keras.Input(shape=(input_dim,), name="voice_features")
    x   = layers.Dense(256, activation="relu")(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.2)(x)
    emb = layers.Dense(embedding_dim, activation="relu", name="voice_embedding")(x)

    # Dual output heads
    motor_out = layers.Dense(1, name="motor_updrs")(emb)
    total_out = layers.Dense(1, name="total_updrs")(emb)

    model = keras.Model(
        inputs=inp,
        outputs={"motor_updrs": motor_out, "total_updrs": total_out},
        name="VoiceTabularModel"
    )
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={"motor_updrs": "mse", "total_updrs": "mse"},
        loss_weights={"motor_updrs": 1.0, "total_updrs": 1.0},
        metrics={"motor_updrs": ["mae"], "total_updrs": ["mae"]}
    )
    return model


# ── Spectrogram CNN branch ────────────────────────────────────────────────
def build_voice_cnn_model(img_size=CNN_IMAGE_SIZE,
                           embedding_dim: int = VOICE_EMBEDDING_DIM):
    """
    Lightweight CNN for Mel-spectrogram images.
    Input: (H, W, 1) → Embedding: (embedding_dim,)
    """
    inp = keras.Input(shape=(*img_size, 1), name="spectrogram")

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(2)(x)
    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    emb = layers.Dense(embedding_dim, activation="relu", name="voice_embedding")(x)

    out = layers.Dense(1, name="updrs_score")(emb)

    model = keras.Model(inputs=inp, outputs={"embedding": emb, "updrs_score": out},
                        name="VoiceCNNModel")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={"updrs_score": "mse"},
        metrics={"updrs_score": ["mae"]}
    )
    return model


_voice_emb_model = None

def get_voice_embedding(model, features: np.ndarray) -> np.ndarray:
    """Extract embedding from trained model (tabular). Sub-model is cached to avoid TF retracing."""
    global _voice_emb_model
    if _voice_emb_model is None:
        _voice_emb_model = keras.Model(
            inputs=model.input,
            outputs=model.get_layer("voice_embedding").output
        )
    return _voice_emb_model(features[np.newaxis, :], training=False)[0].numpy()
