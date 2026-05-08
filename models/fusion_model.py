"""
models/fusion_model.py
───────────────────────
Multi-modal fusion: concatenates voice + gait + handwriting embeddings
+ patient metadata → UPDRS regression + risk classification.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (VOICE_EMBEDDING_DIM, GAIT_EMBEDDING_DIM,
                     HANDWRITING_EMBEDDING_DIM, FUSION_HIDDEN,
                     NUM_RISK_CLASSES, LEARNING_RATE)

PATIENT_META_DIM = 4   # age, sex, disease_duration, medication


def build_fusion_model(voice_dim: int   = VOICE_EMBEDDING_DIM,
                        gait_dim: int    = GAIT_EMBEDDING_DIM,
                        hw_dim: int      = HANDWRITING_EMBEDDING_DIM,
                        meta_dim: int    = PATIENT_META_DIM,
                        n_risk_classes: int = NUM_RISK_CLASSES):
    """
    Fusion model: [voice_emb | gait_emb | hw_emb | patient_meta]
    → motor_UPDRS, total_UPDRS, risk_class
    """
    voice_inp = keras.Input(shape=(voice_dim,), name="voice_embedding")
    gait_inp  = keras.Input(shape=(gait_dim,),  name="gait_embedding")
    hw_inp    = keras.Input(shape=(hw_dim,),    name="hw_embedding")
    meta_inp  = keras.Input(shape=(meta_dim,),  name="patient_meta")

    # Attention-weighted modality combination
    voice_w = layers.Dense(1, activation="sigmoid", name="voice_weight")(voice_inp)
    gait_w  = layers.Dense(1, activation="sigmoid", name="gait_weight")(gait_inp)
    hw_w    = layers.Dense(1, activation="sigmoid", name="hw_weight")(hw_inp)

    voice_attended = layers.Multiply()([voice_inp, voice_w])
    gait_attended  = layers.Multiply()([gait_inp,  gait_w])
    hw_attended    = layers.Multiply()([hw_inp,    hw_w])

    # Concatenate all
    fused = layers.Concatenate(name="fused_embedding")(
        [voice_attended, gait_attended, hw_attended, meta_inp]
    )

    # Shared trunk
    x = layers.Dense(FUSION_HIDDEN, activation="relu")(fused)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(FUSION_HIDDEN // 2, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation="relu")(x)

    # Output heads
    motor_updrs = layers.Dense(1, name="motor_updrs")(x)
    total_updrs = layers.Dense(1, name="total_updrs")(x)
    risk_logits = layers.Dense(n_risk_classes, activation="softmax", name="risk_class")(x)

    model = keras.Model(
        inputs=[voice_inp, gait_inp, hw_inp, meta_inp],
        outputs={
            "motor_updrs": motor_updrs,
            "total_updrs": total_updrs,
            "risk_class":  risk_logits,
        },
        name="FusionModel"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={
            "motor_updrs": "mse",
            "total_updrs": "mse",
            "risk_class":  "sparse_categorical_crossentropy",
        },
        loss_weights={
            "motor_updrs": 1.0,
            "total_updrs": 1.0,
            "risk_class":  0.5,
        },
        metrics={
            "motor_updrs": ["mae"],
            "total_updrs": ["mae"],
            "risk_class":  ["accuracy"],
        }
    )
    return model


_fusion_weight_models = {}

def predict_with_fusion(model, voice_emb, gait_emb, hw_emb, patient_meta):
    """
    Run a single inference.
    Returns dict with UPDRS scores, risk class, and modality weights.
    Sub-models for attention weights are cached to avoid TF retracing.
    """
    inp = [
        tf.convert_to_tensor(voice_emb[np.newaxis, :], dtype=tf.float32),
        tf.convert_to_tensor(gait_emb[np.newaxis, :], dtype=tf.float32),
        tf.convert_to_tensor(hw_emb[np.newaxis, :], dtype=tf.float32),
        tf.convert_to_tensor(patient_meta[np.newaxis, :], dtype=tf.float32),
    ]
    preds = model(inp, training=False)

    risk_probs  = preds["risk_class"][0]
    risk_class  = int(np.argmax(risk_probs))
    risk_labels = ["Slow", "Moderate", "Fast"]

    # Extract attention weights using cached sub-models
    def _weight(layer_name):
        try:
            if layer_name not in _fusion_weight_models:
                _fusion_weight_models[layer_name] = tf.keras.Model(
                    inputs=model.inputs,
                    outputs=model.get_layer(layer_name).output
                )
            return float(_fusion_weight_models[layer_name](inp, training=False)[0][0])
        except Exception:
            return 0.33

    return {
        "motor_updrs":  float(preds["motor_updrs"][0][0]),
        "total_updrs":  float(preds["total_updrs"][0][0]),
        "risk_class":   risk_class,
        "risk_label":   risk_labels[risk_class],
        "risk_probs":   risk_probs.numpy().tolist(),
        "voice_weight": _weight("voice_weight"),
        "gait_weight":  _weight("gait_weight"),
        "hw_weight":    _weight("hw_weight"),
    }
