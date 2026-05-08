"""
explainability/modality_contribution.py
────────────────────────────────────────
SHAP-based explainability for the fusion model.
Shows which modality (voice / gait / handwriting) drives the UPDRS prediction.
"""

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOICE_FEATURE_COLS, VOICE_EMBEDDING_DIM, GAIT_EMBEDDING_DIM, HANDWRITING_EMBEDDING_DIM


def compute_modality_contributions(voice_emb, gait_emb, hw_emb,
                                    voice_weight, gait_weight, hw_weight) -> dict:
    """
    Compute percentage contribution of each modality.
    Combines attention weights with embedding signal strength,
    then blends with a clinical prior to prevent any single modality
    from dominating due to random embedding norms.
    Returns normalised contributions summing to 100%.
    """
    # Attention weight × embedding norm signal
    raw = np.array([
        float(voice_weight) * np.linalg.norm(voice_emb),
        float(gait_weight)  * np.linalg.norm(gait_emb),
        float(hw_weight)    * np.linalg.norm(hw_emb),
    ], dtype=np.float64)
    raw = np.abs(raw)

    # Normalize to sum to 1
    raw_sum = raw.sum() + 1e-9
    raw_pct = raw / raw_sum

    # Blend with a balanced clinical prior (33% each) to avoid collapse
    # Alpha=0.5 means 50% from model signal, 50% from prior
    alpha = 0.5
    prior = np.array([1/3, 1/3, 1/3])
    blended = alpha * raw_pct + (1 - alpha) * prior

    pcts = (blended / blended.sum() * 100).round(1)
    return {
        "voice":       float(pcts[0]),
        "gait":        float(pcts[1]),
        "handwriting": float(pcts[2]),
    }


def compute_voice_feature_importance(model, X_background: np.ndarray,
                                      X_sample: np.ndarray) -> dict:
    """
    SHAP DeepExplainer for voice tabular model.
    Returns feature importance dict {feature_name: shap_value}.
    """
    try:
        import shap
        explainer   = shap.DeepExplainer(model, X_background[:100])
        shap_values = explainer.shap_values(X_sample[np.newaxis, :])

        if isinstance(shap_values, list):
            vals = np.abs(shap_values[0][0])
        else:
            vals = np.abs(shap_values[0])

        importance = {
            feat: round(float(v), 5)
            for feat, v in zip(VOICE_FEATURE_COLS, vals)
        }
        return dict(sorted(importance.items(), key=lambda x: -x[1]))

    except Exception as e:
        print(f"  SHAP error: {e} — using gradient fallback.")
        return _gradient_feature_importance(model, X_sample)


def _gradient_feature_importance(model, X_sample: np.ndarray) -> dict:
    """Fallback: gradient-based feature importance."""
    import tensorflow as tf
    x_tensor = tf.Variable(X_sample[np.newaxis, :].astype(np.float32))
    with tf.GradientTape() as tape:
        preds = model(x_tensor, training=False)
        score = preds["motor_updrs"] if isinstance(preds, dict) else preds
    grads = tape.gradient(score, x_tensor)
    if grads is None:
        return {f: 0.0 for f in VOICE_FEATURE_COLS}

    importance_vals = np.abs(grads.numpy()[0])
    return {
        feat: round(float(v), 5)
        for feat, v in zip(VOICE_FEATURE_COLS, importance_vals[:len(VOICE_FEATURE_COLS)])
    }


def compute_gait_feature_importance(gait_features: dict) -> dict:
    """
    Return gait features sorted by approximate clinical importance.
    """
    weights = {
        "freezing_index":    0.95,
        "stride_variability":0.90,
        "stride_time_std":   0.85,
        "cadence":           0.80,
        "asymmetry":         0.75,
        "stride_time_mean":  0.65,
        "force_cv":          0.60,
        "swing_pct":         0.50,
        "stance_pct":        0.45,
        "force_std":         0.40,
        "force_mean":        0.30,
        "n_strides":         0.10,
    }
    importance = {}
    for feat, val in gait_features.items():
        w = weights.get(feat, 0.5)
        importance[feat] = round(float(abs(val)) * w / 100, 5)

    return dict(sorted(importance.items(), key=lambda x: -x[1]))


def compute_handwriting_feature_importance(hw_features: dict) -> dict:
    """Return handwriting features with clinical weight."""
    weights = {
        "tremor_amplitude":  0.95,
        "tremor_frequency":  0.90,
        "line_smoothness":   0.85,
        "center_drift":      0.75,
        "tightness_cv":      0.70,
        "ink_coverage":      0.50,
        "n_contours":        0.30,
    }
    importance = {}
    for feat, val in hw_features.items():
        w = weights.get(feat, 0.5)
        importance[feat] = round(float(abs(val)) * w, 5)

    return dict(sorted(importance.items(), key=lambda x: -x[1]))
