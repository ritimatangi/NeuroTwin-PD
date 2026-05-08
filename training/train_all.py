"""
training/train_all.py
──────────────────────
End-to-end training pipeline for all PARK models.
Run: python training/train_all.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys, os, json
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (VOICE_DIR, GAIT_DIR, HANDWRITING_DIR, MODELS_DIR,
                    BATCH_SIZE, EPOCHS, VOICE_FEATURE_COLS)
from preprocessing.voice_features    import load_voice_dataset
from preprocessing.gait_features     import load_gait_dataset
from preprocessing.handwriting_features import load_handwriting_dataset
from models.voice_cnn          import build_voice_tabular_model
from models.gait_lstm          import build_gait_lstm_model
from models.handwriting_cnn    import build_handwriting_cnn_model
from models.fusion_model       import build_fusion_model
from models.digital_twin       import build_digital_twin
from sklearn.model_selection   import train_test_split
from sklearn.preprocessing     import StandardScaler
import tensorflow as tf


# ── Utilities ─────────────────────────────────────────────────────────────
def save_model(model, name: str):
    path = Path(MODELS_DIR) / f"{name}.keras"
    model.save(path)
    print(f"  ✓ Saved {name} → {path}")


def make_risk_labels(motor_updrs: np.ndarray) -> np.ndarray:
    """UPDRS → 0=Slow, 1=Moderate, 2=Fast risk."""
    labels = np.zeros(len(motor_updrs), dtype=np.int32)
    labels[motor_updrs >= 20] = 1
    labels[motor_updrs >= 35] = 2
    return labels


# ══════════════════════════════════════════════════════════════════════════
# 1. VOICE MODEL
# ══════════════════════════════════════════════════════════════════════════
def train_voice():
    print("\n[1/4] Training Voice Model ...")
    csv_path = Path(VOICE_DIR) / "parkinsons_telemonitoring.csv"

    if not csv_path.exists():
        print("  ⚠ Voice dataset not found. Run dataset_setup.py first.")
        return None, None

    X, y_motor, y_total, _ = load_voice_dataset(str(csv_path))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    import joblib
    joblib.dump(scaler, Path(MODELS_DIR) / "voice_scaler.pkl")

    X_train, X_val, ym_train, ym_val, yt_train, yt_val = train_test_split(
        X_scaled, y_motor, y_total, test_size=0.2, random_state=42
    )

    model = build_voice_tabular_model(input_dim=X.shape[1])

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5, verbose=0)
    ]

    model.fit(
        X_train,
        {"motor_updrs": ym_train, "total_updrs": yt_train},
        validation_data=(X_val, {"motor_updrs": ym_val, "total_updrs": yt_val}),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=callbacks, verbose=1
    )

    save_model(model, "voice_model")
    return model, scaler


# ══════════════════════════════════════════════════════════════════════════
# 2. GAIT MODEL
# ══════════════════════════════════════════════════════════════════════════
def train_gait():
    print("\n[2/4] Training Gait LSTM Model ...")
    sequences, labels, _ = load_gait_dataset(str(GAIT_DIR))

    if len(sequences) == 0:
        print("  ⚠ Gait dataset empty. Run dataset_setup.py first.")
        return None

    n_sensors  = sequences.shape[2]
    X_train, X_val, y_train, y_val = train_test_split(
        sequences, labels, test_size=0.2, random_state=42
    )

    # Fake UPDRS severity from label (proxy for training)
    sev_train = (y_train * 30 + np.random.normal(0, 5, len(y_train))).clip(0, 60).astype(np.float32)
    sev_val   = (y_val   * 30 + np.random.normal(0, 5, len(y_val))).clip(0, 60).astype(np.float32)

    model = build_gait_lstm_model(n_sensors=n_sensors)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    ]

    model.fit(
        X_train,
        {"pd_probability": y_train, "gait_severity": sev_train},
        validation_data=(X_val, {"pd_probability": y_val, "gait_severity": sev_val}),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=callbacks, verbose=1
    )

    save_model(model, "gait_model")
    return model


# ══════════════════════════════════════════════════════════════════════════
# 3. HANDWRITING MODEL
# ══════════════════════════════════════════════════════════════════════════
def train_handwriting():
    print("\n[3/4] Training Handwriting CNN Model ...")
    X, y = load_handwriting_dataset(str(HANDWRITING_DIR))

    if len(X) == 0:
        print("  ⚠ Handwriting dataset empty. Run dataset_setup.py first.")
        return None

    severity = (y * 25 + np.random.normal(0, 5, len(y))).clip(0, 50).astype(np.float32)

    X_train, X_val, y_train, y_val, sev_train, sev_val = train_test_split(
        X, y, severity, test_size=0.2, random_state=42
    )

    model = build_handwriting_cnn_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
    ]

    model.fit(
        X_train,
        {"pd_class": y_train, "hw_severity": sev_train},
        validation_data=(X_val, {"pd_class": y_val, "hw_severity": sev_val}),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=callbacks, verbose=1
    )

    save_model(model, "handwriting_model")
    return model


# ══════════════════════════════════════════════════════════════════════════
# 4. FUSION + DIGITAL TWIN (on synthetic fusion data)
# ══════════════════════════════════════════════════════════════════════════
def train_fusion_and_twin():
    print("\n[4/4] Training Fusion Model + Digital Twin ...")
    from config import VOICE_EMBEDDING_DIM, GAIT_EMBEDDING_DIM, HANDWRITING_EMBEDDING_DIM

    N = 2000
    np.random.seed(42)

    # Simulate embeddings
    voice_emb = np.random.randn(N, VOICE_EMBEDDING_DIM).astype(np.float32)
    gait_emb  = np.random.randn(N, GAIT_EMBEDDING_DIM).astype(np.float32)
    hw_emb    = np.random.randn(N, HANDWRITING_EMBEDDING_DIM).astype(np.float32)
    meta      = np.random.rand(N, 4).astype(np.float32)

    # Simulate UPDRS (correlated with embeddings)
    motor_updrs = np.clip(
        20 + 10 * np.mean(np.abs(voice_emb[:, :10]), axis=1)
           +  8 * np.mean(np.abs(gait_emb[:, :10]), axis=1)
           +  5 * np.mean(np.abs(hw_emb[:, :10]), axis=1)
           + np.random.normal(0, 3, N),
        5, 55
    ).astype(np.float32)
    total_updrs = (motor_updrs * 1.4 + np.random.normal(0, 2, N)).clip(7, 77).astype(np.float32)
    risk_labels = make_risk_labels(motor_updrs)

    # Split
    split = int(0.8 * N)
    def s(arr): return arr[:split], arr[split:]

    v_tr, v_val = s(voice_emb)
    g_tr, g_val = s(gait_emb)
    h_tr, h_val = s(hw_emb)
    m_tr, m_val = s(meta)
    mot_tr, mot_val = s(motor_updrs)
    tot_tr, tot_val = s(total_updrs)
    risk_tr, risk_val = s(risk_labels)

    fusion = build_fusion_model()
    fusion.fit(
        [v_tr, g_tr, h_tr, m_tr],
        {"motor_updrs": mot_tr, "total_updrs": tot_tr, "risk_class": risk_tr},
        validation_data=(
            [v_val, g_val, h_val, m_val],
            {"motor_updrs": mot_val, "total_updrs": tot_val, "risk_class": risk_val}
        ),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)],
        verbose=1
    )
    save_model(fusion, "fusion_model")

    # Digital twin
    state_dim  = VOICE_EMBEDDING_DIM + GAIT_EMBEDDING_DIM + HANDWRITING_EMBEDDING_DIM + 4
    state      = np.hstack([voice_emb, gait_emb, hw_emb, meta]).astype(np.float32)
    twin_y_3m  = (motor_updrs + np.random.normal(1.5, 1, N)).clip(0, 108).astype(np.float32)
    twin_y_6m  = (motor_updrs + np.random.normal(3.0, 2, N)).clip(0, 108).astype(np.float32)
    twin_y_12m = (motor_updrs + np.random.normal(6.0, 4, N)).clip(0, 108).astype(np.float32)

    twin = build_digital_twin(state_dim=state_dim)
    twin.fit(
        state,
        {"updrs_3m": twin_y_3m, "updrs_6m": twin_y_6m, "updrs_12m": twin_y_12m,
         "conf_3m": np.ones(N), "conf_6m": np.ones(N)*1.5, "conf_12m": np.ones(N)*2},
        epochs=30, batch_size=BATCH_SIZE, verbose=1,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)]
    )
    save_model(twin, "digital_twin")
    return fusion, twin


# ── Main ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("  PARK — Model Training Pipeline")
    print("=" * 60)
    train_voice()
    train_gait()
    train_handwriting()
    train_fusion_and_twin()
    print("\n✅ All models trained and saved to models/saved/")
