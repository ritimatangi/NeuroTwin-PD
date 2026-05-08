"""
app.py — PARK Flask Application
"""

import os
import json
import uuid
import numpy as np
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory
from werkzeug.utils import secure_filename
import sys

sys.path.insert(0, str(Path(__file__).parent))
from config import (UPLOAD_FOLDER, MODELS_DIR, ALLOWED_AUDIO_EXT,
                    ALLOWED_IMAGE_EXT, ALLOWED_CSV_EXT, SECRET_KEY,
                    MAX_CONTENT_LENGTH, VOICE_FEATURE_COLS, RISK_COLORS)

from routes.chatbot import chatbot_bp

from flask_cors import CORS

app = Flask(__name__)
CORS(app)
app.config["SECRET_KEY"]         = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"]      = UPLOAD_FOLDER

app.register_blueprint(chatbot_bp)

# ── In-memory result cache (avoids sessionStorage reliability issues) ─────
# Maps result_id -> dashboard payload dict. Capped at 100 entries.
_result_cache = {}

def cache_result(payload: dict) -> str:
    result_id = str(uuid.uuid4())
    if len(_result_cache) >= 100:
        oldest = next(iter(_result_cache))
        del _result_cache[oldest]
    _result_cache[result_id] = payload
    return result_id

# ── Lazy model loading ────────────────────────────────────────────────────
_models = {}

def get_model(name):
    if name not in _models:
        import tensorflow as tf
        path = Path(MODELS_DIR) / f"{name}.keras"
        if path.exists():
            _models[name] = tf.keras.models.load_model(str(path))
        else:
            _models[name] = None
    return _models[name]

def get_scaler():
    if "voice_scaler" not in _models:
        try:
            import joblib
            import warnings
            from sklearn.exceptions import InconsistentVersionWarning
            path = Path(MODELS_DIR) / "voice_scaler.pkl"
            if path.exists():
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
                    scaler = joblib.load(path)
                    _models["voice_scaler"] = scaler
                    # Re-save to fix the warning permanently
                    try:
                        joblib.dump(scaler, path)
                    except: pass
            else:
                _models["voice_scaler"] = None
        except Exception as e:
            print(f"  [PARK] Error loading scaler: {e}")
            _models["voice_scaler"] = None
    return _models["voice_scaler"]


# ── File helpers ──────────────────────────────────────────────────────────
def allowed_file(filename, allowed_set):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in allowed_set

def save_upload(file, allowed_set) -> str:
    if not file or file.filename == "":
        return None
    if not allowed_file(file.filename, allowed_set):
        return None
    fname = secure_filename(file.filename)
    path  = os.path.join(app.config["UPLOAD_FOLDER"], fname)
    file.save(path)
    return path


# ── Routes ────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.
    Accepts multipart form with:
      - voice_file  : audio file
      - gait_file   : CSV/TXT gait data
      - spiral_file : PNG/JPG spiral image
      - age, sex, disease_duration, on_medication : patient metadata
    Returns full dashboard JSON.
    """
    try:
        # ── 1. Save uploaded files ────────────────────────────────────────
        voice_path  = save_upload(request.files.get("voice_file"),  ALLOWED_AUDIO_EXT)
        gait_path   = save_upload(request.files.get("gait_file"),   ALLOWED_CSV_EXT)
        spiral_path = save_upload(request.files.get("spiral_file"), ALLOWED_IMAGE_EXT)

        # ── 2. Patient metadata ───────────────────────────────────────────
        age               = float(request.form.get("age", 65))
        sex               = int(request.form.get("sex", 0))
        disease_duration  = float(request.form.get("disease_duration", 5))
        on_medication     = int(request.form.get("on_medication", 1))
        patient_name      = request.form.get("patient_name", "").strip() or "Patient"
        doctor_name       = request.form.get("doctor_name", "").strip() or "Attending Neurologist"

        patient_info = {
            "age": age, "sex": "Male" if sex == 0 else "Female",
            "disease_duration_years": disease_duration,
            "on_medication": bool(on_medication),
            "patient_name": patient_name,
            "doctor_name": doctor_name,
        }

        from preprocessing.patient_encoder import encode_patient
        patient_meta = encode_patient(age, sex, disease_duration, on_medication)

        # ── 3. Voice features ─────────────────────────────────────────────
        voice_features = {}
        voice_emb      = np.zeros(128, dtype=np.float32)

        if voice_path:
            from preprocessing.voice_features import extract_voice_features_from_audio
            voice_features = extract_voice_features_from_audio(voice_path)
            voice_model    = get_model("voice_model")
            if voice_model:
                import pandas as pd
                from config import VOICE_FEATURE_COLS
                feat_vec = np.array([voice_features.get(c, 0.0) for c in VOICE_FEATURE_COLS], dtype=np.float32)
                scaler   = get_scaler()
                if scaler:
                    feat_vec = scaler.transform(feat_vec[np.newaxis, :])[0]
                from models.voice_cnn import get_voice_embedding
                voice_emb = get_voice_embedding(voice_model, feat_vec)
        else:
            # Simulate from patient metadata for demo
            np.random.seed(int(age))
            voice_features = {c: float(np.random.uniform(0.001, 0.05)) for c in VOICE_FEATURE_COLS}
            voice_emb      = np.random.randn(128).astype(np.float32)

        # ── 4. Gait features ──────────────────────────────────────────────
        gait_features = {}
        gait_emb      = np.zeros(128, dtype=np.float32)
        gait_seq      = None

        if gait_path:
            from preprocessing.gait_features import (load_gait_file,
                                                      extract_gait_features,
                                                      gait_to_sequence)
            gait_df       = load_gait_file(gait_path)
            gait_features = extract_gait_features(gait_df)
            gait_seq      = gait_to_sequence(gait_df)
            gait_model    = get_model("gait_model")
            if gait_model and gait_seq is not None:
                from models.gait_lstm import get_gait_embedding
                gait_emb = get_gait_embedding(gait_model, gait_seq)
        else:
            np.random.seed(int(age) + 1)
            gait_features = {
                "stride_time_mean": 1.2, "stride_time_std": 0.18,
                "cadence": 90, "stride_variability": 0.15,
                "freezing_index": 1.8, "stance_pct": 62, "swing_pct": 38,
                "asymmetry": 0.12, "force_mean": 65, "force_std": 12,
                "force_cv": 0.18, "n_strides": 120
            }
            gait_emb = np.random.randn(128).astype(np.float32)

        # ── 5. Handwriting features ───────────────────────────────────────
        hw_features = {}
        hw_emb      = np.zeros(128, dtype=np.float32)

        if spiral_path:
            from preprocessing.handwriting_features import (
                load_and_preprocess, extract_handwriting_features)
            hw_features = extract_handwriting_features(spiral_path)
            hw_img      = load_and_preprocess(spiral_path)
            hw_model    = get_model("handwriting_model")
            if hw_model:
                from models.handwriting_cnn import get_handwriting_embedding
                hw_emb = get_handwriting_embedding(hw_model, hw_img)
        else:
            np.random.seed(int(age) + 2)
            hw_features = {
                "tremor_amplitude": 0.15, "line_smoothness": 8.5,
                "tightness_cv": 0.22, "ink_coverage": 0.04,
                "center_drift": 0.08, "tremor_frequency": 5.1, "n_contours": 4
            }
            hw_emb = np.random.randn(128).astype(np.float32)

        # ── 6. Fusion prediction ──────────────────────────────────────────
        fusion_model = get_model("fusion_model")
        if fusion_model:
            from models.fusion_model import predict_with_fusion
            updrs_result = predict_with_fusion(fusion_model, voice_emb, gait_emb, hw_emb, patient_meta)
        else:
            # Heuristic fallback
            base_updrs   = 15 + disease_duration * 1.5 + (age - 50) * 0.3
            updrs_result = {
                "motor_updrs": float(np.clip(base_updrs + np.random.normal(0, 3), 5, 55)),
                "total_updrs": float(np.clip(base_updrs * 1.4 + np.random.normal(0, 3), 7, 77)),
                "risk_class": 1, "risk_label": "Moderate",
                "risk_probs": [0.2, 0.5, 0.3],
                "voice_weight": 0.4, "gait_weight": 0.35, "hw_weight": 0.25
            }

        # ── 7. Digital twin / progression ────────────────────────────────
        twin_model  = get_model("digital_twin")
        import tensorflow as tf
        patient_state = tf.concat([
            tf.convert_to_tensor(voice_emb, dtype=tf.float32),
            tf.convert_to_tensor(gait_emb, dtype=tf.float32),
            tf.convert_to_tensor(hw_emb, dtype=tf.float32),
            tf.convert_to_tensor(patient_meta, dtype=tf.float32)
        ], axis=0)

        from models.digital_twin import forecast_progression
        progression = forecast_progression(twin_model, patient_state, updrs_result["motor_updrs"])

        # ── 8. Explainability ─────────────────────────────────────────────
        from explainability.modality_contribution import (
            compute_modality_contributions,
            compute_voice_feature_importance,
            compute_gait_feature_importance,
            compute_handwriting_feature_importance
        )
        contributions   = compute_modality_contributions(
            voice_emb, gait_emb, hw_emb,
            updrs_result["voice_weight"],
            updrs_result["gait_weight"],
            updrs_result["hw_weight"]
        )

        # Always build voice importance from extracted features, normalized 0–1 by feature max ranges
        _voice_ranges = {
            "Jitter(%)": 2.0, "Jitter(Abs)": 0.0002, "Jitter:RAP": 1.0,
            "Jitter:PPQ5": 1.0, "Jitter:DDP": 3.0, "Shimmer": 1.0,
            "Shimmer(dB)": 2.0, "Shimmer:APQ3": 1.0, "Shimmer:APQ5": 1.0,
            "Shimmer:APQ11": 1.0, "Shimmer:DDA": 3.0, "NHR": 1.0,
            "HNR": 40.0, "RPDE": 1.0, "DFA": 1.5, "PPE": 1.0,
        }
        voice_importance = {}
        for c in VOICE_FEATURE_COLS:
            raw = voice_features.get(c, 0.0)
            # PPE can be negative (disordered voice) — use absolute value
            # Clamp to [0, 1] after range-normalization to keep charts readable
            normalized = min(abs(float(raw)) / _voice_ranges.get(c, 1.0), 1.0)
            voice_importance[c] = round(normalized, 5)
        voice_importance = dict(sorted(voice_importance.items(), key=lambda x: -x[1]))
        gait_importance  = compute_gait_feature_importance(gait_features)
        hw_importance    = compute_handwriting_feature_importance(hw_features)

        # ── 9. Gemini report ──────────────────────────────────────────────
        from recommendations.gemini_report import generate_clinical_report
        report = generate_clinical_report(
            patient_info, updrs_result, progression,
            contributions, voice_features, gait_features, hw_features
        )

        # ── 10. Build dashboard payload ───────────────────────────────────
        from utils.visualize import build_dashboard_payload
        payload = build_dashboard_payload(
            updrs_result, progression, contributions,
            voice_importance, gait_importance, hw_importance, report
        )
        payload["patient"] = patient_info

        result_id = cache_result(payload)
        return jsonify({"success": True, "result_id": result_id})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/demo", methods=["GET"])
def demo():
    """Return a pre-computed demo result without file uploads."""
    import random
    random.seed(42)
    np.random.seed(42)

    demo_payload = {
        "charts": {
            "updrs_gauge": {
                "type": "gauge_pair",
                "motor": {"value": 28.4, "max": 56, "label": "Motor UPDRS", "color": "#f39c12"},
                "total": {"value": 41.2, "max": 108, "label": "Total UPDRS", "color": "#27ae60"}
            },
            "progression": {
                "type": "line_forecast",
                "x": [0, 3, 6, 12],
                "y": [28.4, 30.1, 32.5, 36.8],
                "conf": [0, 1.5, 2.5, 4.0],
                "risk": "Moderate", "color": "#f39c12",
                "x_label": "Months from now", "y_label": "UPDRS Score",
                "title": "Predicted Disease Progression"
            },
            "contributions": {
                "type": "donut",
                "labels": ["Voice", "Gait", "Handwriting"],
                "values": [42.3, 35.1, 22.6],
                "colors": ["#3498db", "#2ecc71", "#e67e22"],
                "title": "Biomarker Contribution to UPDRS"
            },
            "voice_features": {
                "type": "hbar",
                "labels": ["PPE", "HNR", "Shimmer", "Jitter(%)", "RPDE", "DFA", "NHR"],
                "values": [0.041, 0.038, 0.029, 0.022, 0.018, 0.015, 0.010],
                "color": "#3498db", "title": "Top Voice Features (Importance)"
            },
            "gait_features": {
                "type": "hbar",
                "labels": ["freezing_index", "stride_variability", "cadence", "asymmetry", "force_cv"],
                "values": [0.095, 0.081, 0.072, 0.055, 0.044],
                "color": "#2ecc71", "title": "Gait Feature Importance"
            },
            "hw_features": {
                "type": "hbar",
                "labels": ["tremor_amplitude", "tremor_frequency", "line_smoothness", "center_drift"],
                "values": [0.143, 0.117, 0.092, 0.071],
                "color": "#e67e22", "title": "Handwriting Feature Importance"
            },
            "risk_badge": {
                "type": "risk_badge",
                "label": "Moderate",
                "color": "#f39c12",
                "probs": [0.18, 0.62, 0.20],
                "risk_labels": ["Slow", "Moderate", "Fast"]
            }
        },
        "summary": {
            "motor_updrs": 28.4, "total_updrs": 41.2,
            "risk_label": "Moderate", "risk_color": "#f39c12",
            "forecast_3m": 30.1, "forecast_6m": 32.5, "forecast_12m": 36.8
        },
        "report": "DEMO REPORT: This patient shows moderate Parkinson's Disease progression. Voice dysphonia is the dominant biomarker (42.3%). Recommend LSVT LOUD therapy and 3-month follow-up.",
        "patient": {
            "age": 68, "sex": "Male",
            "disease_duration_years": 6, "on_medication": True
        }
    }
    result_id = cache_result(demo_payload)
    return jsonify({"success": True, "result_id": result_id, "data": demo_payload})


@app.route("/api/result/<result_id>", methods=["GET"])
def get_result(result_id):
    """Retrieve a cached prediction result by ID."""
    payload = _result_cache.get(result_id)
    if payload is None:
        return jsonify({"success": False, "error": "Result not found or expired"}), 404
    return jsonify({"success": True, "data": payload})


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "PARK"})


def _warmup_models():
    """Pre-load all models at startup so the first /api/predict request is fast."""
    print("  [PARK] Pre-loading AI models synchronously...")
    for name in ["voice_model", "gait_model", "handwriting_model",
                 "fusion_model", "digital_twin"]:
        m = get_model(name)
        status = "OK" if m else "missing"
        print(f"  [PARK]   {name}: {status}")
    get_scaler()
    print("  [PARK] Models ready.")


if __name__ == "__main__":
    _warmup_models()
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)
