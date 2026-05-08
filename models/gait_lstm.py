"""
models/gait_lstm.py
────────────────────
Stacked LSTM for gait time-series classification and UPDRS regression.
Input: (timesteps, n_sensors)  →  embedding (128-dim) + PD score

Changes from original:
  - Added recurrent_dropout=0.1 to second BiLSTM layer (was missing)
  - Added L2 kernel + recurrent_kernel regularization to both LSTM layers
  - Reduced head Dense(256→128) + added L2 regularization
  - Increased head Dropout(0.3→0.4)
  - Fixed build_gait_forecaster: added dropout + L2 (was completely unregularized)
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GAIT_EMBEDDING_DIM, LSTM_TIMESTEPS, LSTM_HIDDEN, LSTM_LAYERS, LEARNING_RATE


def build_gait_lstm_model(n_sensors: int = 16,
                           timesteps: int = LSTM_TIMESTEPS,
                           embedding_dim: int = GAIT_EMBEDDING_DIM):
    """
    Bidirectional stacked LSTM for gait sequences.

    Regularization strategy (small dataset — 332 samples):
      • dropout=0.2 on input-to-hidden connections (both layers)
      • recurrent_dropout=0.1 on hidden-to-hidden connections (both layers)
      • L2(1e-4) on kernel + recurrent_kernel weights (both layers)
      • Dense head reduced 256→128 + L2 + Dropout(0.4)
    """
    inp = keras.Input(shape=(timesteps, n_sensors), name="gait_sequence")

    _l2 = keras.regularizers.l2(1e-4)

    # ── Stacked Bidirectional LSTM ───────────────────────────────────────
    x = layers.Bidirectional(
        layers.LSTM(
            LSTM_HIDDEN,
            return_sequences=True,
            dropout=0.2,
            recurrent_dropout=0.1,
            kernel_regularizer=_l2,          # ← NEW
            recurrent_regularizer=_l2,       # ← NEW
        )
    )(inp)

    x = layers.Bidirectional(
        layers.LSTM(
            LSTM_HIDDEN // 2,
            return_sequences=False,
            dropout=0.2,
            recurrent_dropout=0.1,           # ← NEW (was missing)
            kernel_regularizer=_l2,          # ← NEW
            recurrent_regularizer=_l2,       # ← NEW
        )
    )(x)

    # ── Head ────────────────────────────────────────────────────────────
    x = layers.Dense(
            128,                             # ← reduced from 256
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(1e-4)   # ← NEW
        )(x)
    x = layers.Dropout(0.4)(x)              # ← increased from 0.3

    emb = layers.Dense(embedding_dim, activation="relu", name="gait_embedding")(x)

    # ── Output heads ────────────────────────────────────────────────────
    # Classification: PD vs Control
    pd_prob  = layers.Dense(1, activation="sigmoid", name="pd_probability")(emb)
    # Severity estimation (UPDRS proxy)
    severity = layers.Dense(1, name="gait_severity")(emb)

    model = keras.Model(
        inputs=inp,
        outputs={"pd_probability": pd_prob, "gait_severity": severity},
        name="GaitLSTMModel"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={
            "pd_probability": "binary_crossentropy",
            "gait_severity":  "mse",
        },
        loss_weights={
            "pd_probability": 1.0,
            "gait_severity":  0.5,
        },
        metrics={
            "pd_probability": ["accuracy"],
            "gait_severity":  ["mae"],
        }
    )
    return model


def build_gait_forecaster(embedding_dim: int = GAIT_EMBEDDING_DIM,
                           forecast_steps: int = 3):
    """
    LSTM forecaster: sequence of embeddings → future UPDRS at t+3, t+6, t+12 months.
    Input shape: (history_len, embedding_dim)

    Regularization added (was completely unregularized in original):
      • dropout + recurrent_dropout on LSTM
      • L2 on LSTM kernel + recurrent_kernel
      • L2 on Dense(64)
      • Dropout(0.3) before output layer
    """
    _l2 = keras.regularizers.l2(1e-4)

    inp = keras.Input(shape=(None, embedding_dim), name="gait_history")

    x = layers.LSTM(
            128,
            return_sequences=False,
            dropout=0.2,                     # ← NEW
            recurrent_dropout=0.1,           # ← NEW
            kernel_regularizer=_l2,          # ← NEW
            recurrent_regularizer=_l2,       # ← NEW
        )(inp)

    x = layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=_l2           # ← NEW
        )(x)
    x = layers.Dropout(0.3)(x)              # ← NEW

    out = layers.Dense(forecast_steps, name="updrs_forecast")(x)

    model = keras.Model(inputs=inp, outputs=out, name="GaitForecaster")
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss="mse",
        metrics=["mae"]
    )
    return model


_gait_emb_model = None

def get_gait_embedding(model, sequence: np.ndarray) -> np.ndarray:
    """Extract embedding (1, timesteps, sensors) → (embedding_dim,). Sub-model is cached."""
    global _gait_emb_model
    if _gait_emb_model is None:
        _gait_emb_model = keras.Model(
            inputs=model.input,
            outputs=model.get_layer("gait_embedding").output
        )
    return _gait_emb_model(sequence[np.newaxis, ...], training=False)[0].numpy()