"""
models/handwriting_cnn.py
──────────────────────────
ResNet-style CNN for spiral/handwriting image classification.
Input: (128, 128, 1) → embedding (128-dim) + PD binary classification

Changes from original:
  - Added Dropout(0.2) inside residual_block after second BN
  - Reduced head Dense(256→128) + added L2 regularization
  - Increased head Dropout(0.4→0.5)
  - Removed final residual_block(128, stride=2) — too deep for small dataset
  - Reduced hw_severity loss weight (0.3→0.1) to avoid pulling gradients
    away from classification during early epochs
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import HANDWRITING_EMBEDDING_DIM, CNN_IMAGE_SIZE, LEARNING_RATE


def residual_block(x, filters, stride=1, dropout_rate=0.2):
    """
    Basic residual block with dropout after second BN.
    dropout_rate=0.2 by default; pass 0.0 to disable for a specific block.
    """
    shortcut = x

    x = layers.Conv2D(filters, 3, strides=stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_rate)(x)          # ← NEW: regularise backbone

    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride)(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x


def build_handwriting_cnn_model(img_size=CNN_IMAGE_SIZE,
                                  embedding_dim: int = HANDWRITING_EMBEDDING_DIM):
    """
    Small ResNet for grayscale spiral images.

    Architecture (128×128 input):
        Stem      → 32×32 feature map  (stride-2 conv + stride-2 maxpool)
        Stage 1   → 32×32  (2× ResBlock, 32 filters)
        Stage 2   → 16×16  (ResBlock stride-2, 64 filters)
        Stage 3   → 16×16  (ResBlock, 64 filters)
        [removed] → 8×8 stage with 128 filters — too aggressive for small data
        GAP → Dense(128) → Dropout(0.5) → Embedding(embedding_dim)
    """
    inp = keras.Input(shape=(*img_size, 1), name="spiral_image")

    # ── Stem ────────────────────────────────────────────────────────────
    x = layers.Conv2D(32, 7, strides=2, padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

    # ── Residual stages ─────────────────────────────────────────────────
    x = residual_block(x, 32)                    # 32×32, 32-ch
    x = residual_block(x, 32)                    # 32×32, 32-ch
    x = residual_block(x, 64, stride=2)          # 16×16, 64-ch
    x = residual_block(x, 64)                    # 16×16, 64-ch
    # REMOVED: residual_block(x, 128, stride=2) — overkill for small dataset

    # ── Head ────────────────────────────────────────────────────────────
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(
            128,                                 # ← reduced from 256
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(1e-4)   # ← NEW
        )(x)
    x = layers.Dropout(0.5)(x)                  # ← increased from 0.4

    emb = layers.Dense(
            embedding_dim,
            activation="relu",
            name="hw_embedding"
        )(x)

    # ── Output heads ────────────────────────────────────────────────────
    # Classification: PD (1) vs Healthy (0)
    pd_class = layers.Dense(1, activation="sigmoid", name="pd_class")(emb)
    # Severity score
    severity = layers.Dense(1, name="hw_severity")(emb)

    model = keras.Model(
        inputs=inp,
        outputs={"pd_class": pd_class, "hw_severity": severity},
        name="HandwritingCNNModel"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(LEARNING_RATE),
        loss={
            "pd_class":    "binary_crossentropy",
            "hw_severity": "mse",
        },
        loss_weights={
            "pd_class":    1.0,
            "hw_severity": 0.1,          # ← reduced from 0.3; don't let
        },                               #   regression distract classifier
        metrics={"pd_class": ["accuracy"]}
    )
    return model


_hw_emb_model = None

def get_handwriting_embedding(model, image: np.ndarray) -> np.ndarray:
    """Extract embedding from (H, W, 1) image → (embedding_dim,). Sub-model is cached."""
    global _hw_emb_model
    if _hw_emb_model is None:
        _hw_emb_model = keras.Model(
            inputs=model.input,
            outputs=model.get_layer("hw_embedding").output
        )
    return _hw_emb_model(image[np.newaxis, ...], training=False)[0].numpy()