"""
models/digital_twin.py
───────────────────────
Patient Digital Twin: encodes patient state and forecasts future UPDRS
at 3, 6, and 12 months ahead using a temporal neural network.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import LEARNING_RATE, RISK_LABELS, RISK_COLORS


def build_digital_twin(state_dim: int = 388,   # 128+128+128+4 embeddings
                         hidden: int = 256):
    """
    Neural network that represents the patient's current state
    and predicts progression metrics.
    Input: concatenated [voice_emb | gait_emb | hw_emb | patient_meta]
    Output: forecasts for 3/6/12 months
    """
    inp = keras.Input(shape=(state_dim,), name="patient_state")

    x = layers.Dense(hidden, activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(hidden // 2, activation="relu")(x)
    x = layers.Dense(128, activation="relu")(x)

    # Separate heads for each time horizon
    forecast_3m  = layers.Dense(1, name="updrs_3m")(x)
    forecast_6m  = layers.Dense(1, name="updrs_6m")(x)
    forecast_12m = layers.Dense(1, name="updrs_12m")(x)

    # Confidence estimates (variance heads)
    conf_3m  = layers.Dense(1, activation="softplus", name="conf_3m")(x)
    conf_6m  = layers.Dense(1, activation="softplus", name="conf_6m")(x)
    conf_12m = layers.Dense(1, activation="softplus", name="conf_12m")(x)

    model = keras.Model(
        inputs=inp,
        outputs={
            "updrs_3m":  forecast_3m,
            "updrs_6m":  forecast_6m,
            "updrs_12m": forecast_12m,
            "conf_3m":   conf_3m,
            "conf_6m":   conf_6m,
            "conf_12m":  conf_12m,
        },
        name="DigitalTwin"
    )
    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={k: "mse" for k in ["updrs_3m", "updrs_6m", "updrs_12m",
                                   "conf_3m", "conf_6m", "conf_12m"]},
        loss_weights={"updrs_3m": 1.0, "updrs_6m": 1.0, "updrs_12m": 1.0,
                      "conf_3m": 0.1, "conf_6m": 0.1, "conf_12m": 0.1}
    )
    return model


def forecast_progression(twin_model, patient_state: np.ndarray,
                          current_updrs: float) -> dict:
    """
    Given current patient state vector, predict UPDRS at future time points.
    Falls back to trend-based estimation if model outputs unrealistic values.
    """
    use_fallback = True
    conf_3m = conf_6m = conf_12m = 2.0

    try:
        preds = twin_model(patient_state[np.newaxis, :], training=False)
        updrs_3m  = float(preds["updrs_3m"][0][0])
        updrs_6m  = float(preds["updrs_6m"][0][0])
        updrs_12m = float(preds["updrs_12m"][0][0])
        conf_3m   = float(preds["conf_3m"][0][0])
        conf_6m   = float(preds["conf_6m"][0][0])
        conf_12m  = float(preds["conf_12m"][0][0])

        # Sanity check: model outputs should be close to current_updrs
        # If they're wildly off (untrained model), fall back to heuristic
        reasonable = (
            abs(updrs_3m  - current_updrs) < 30 and
            abs(updrs_6m  - current_updrs) < 40 and
            abs(updrs_12m - current_updrs) < 50 and
            0 <= updrs_3m <= 108 and
            0 <= updrs_6m <= 108 and
            0 <= updrs_12m <= 108
        )
        if reasonable:
            use_fallback = False
    except Exception:
        pass

    if use_fallback:
        rate = _estimate_progression_rate(current_updrs)
        updrs_3m  = current_updrs + rate * 3
        updrs_6m  = current_updrs + rate * 6
        updrs_12m = current_updrs + rate * 12
        conf_3m, conf_6m, conf_12m = rate * 1.5, rate * 2.5, rate * 4.0

    # Clip to valid UPDRS range (0–108)
    updrs_3m  = float(np.clip(updrs_3m,  0, 108))
    updrs_6m  = float(np.clip(updrs_6m,  0, 108))
    updrs_12m = float(np.clip(updrs_12m, 0, 108))
    conf_3m   = float(np.clip(conf_3m,   0, 10))
    conf_6m   = float(np.clip(conf_6m,   0, 15))
    conf_12m  = float(np.clip(conf_12m,  0, 20))

    # Risk classification from trajectory slope
    slope = (updrs_12m - current_updrs) / 12.0
    if slope < 0.3:
        risk_id, risk_label = 0, "Slow"
    elif slope < 0.8:
        risk_id, risk_label = 1, "Moderate"
    else:
        risk_id, risk_label = 2, "Fast"

    return {
        "current": round(current_updrs, 2),
        "months_3":  round(updrs_3m,  2),
        "months_6":  round(updrs_6m,  2),
        "months_12": round(updrs_12m, 2),
        "conf_3m":   round(conf_3m,   2),
        "conf_6m":   round(conf_6m,   2),
        "conf_12m":  round(conf_12m,  2),
        "risk_id":    risk_id,
        "risk_label": risk_label,
        "risk_color": RISK_COLORS[risk_id],
        "slope_per_month": round(slope, 3),
        "timeline": [0, 3, 6, 12],
        "updrs_timeline": [
            round(current_updrs, 2),
            round(updrs_3m,  2),
            round(updrs_6m,  2),
            round(updrs_12m, 2),
        ]
    }


def _estimate_progression_rate(updrs: float) -> float:
    """Estimate monthly UPDRS increase based on current severity."""
    if updrs < 20:
        return 0.2   # mild: slow progression
    elif updrs < 40:
        return 0.5   # moderate
    else:
        return 1.0   # severe: fast progression
