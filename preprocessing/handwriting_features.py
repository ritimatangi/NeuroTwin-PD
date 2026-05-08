"""
preprocessing/handwriting_features.py
──────────────────────────────────────
Extracts tremor and drawing-quality features from spiral images.
"""

import numpy as np
import cv2
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import CNN_IMAGE_SIZE


def load_and_preprocess(image_path: str, size=CNN_IMAGE_SIZE) -> np.ndarray:
    """
    Load spiral image, convert to grayscale, resize, normalize.
    Returns float32 array (H, W, 1) in [0, 1].
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    normalized = resized.astype(np.float32) / 255.0
    return normalized[..., np.newaxis]   # (H, W, 1)


def extract_handwriting_features(image_path: str) -> dict:
    """
    Extract scalar clinical features from a spiral image.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return _empty_features()

    gray   = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w   = gray.shape
    cx, cy = w // 2, h // 2

    # ── Edge detection ────────────────────────────────────────────────────
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 30, 100)

    # ── Contour extraction ────────────────────────────────────────────────
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # ── Tremor amplitude (deviation from ideal spiral) ────────────────────
    tremor_amp = _compute_tremor_amplitude(gray, cx, cy)

    # ── Line smoothness (curvature variance) ─────────────────────────────
    smoothness = _compute_smoothness(contours)

    # ── Spiral tightness (inter-arc spacing consistency) ──────────────────
    tightness_cv = _compute_tightness(gray, cx, cy)

    # ── Drawing area coverage ─────────────────────────────────────────────
    ink_pixels   = np.sum(gray < 128)
    coverage     = float(ink_pixels) / (h * w)

    # ── Center accuracy ───────────────────────────────────────────────────
    if contours:
        all_pts = np.vstack(contours).squeeze()
        if all_pts.ndim == 2:
            centroid_x = float(np.mean(all_pts[:, 0]))
            centroid_y = float(np.mean(all_pts[:, 1]))
            center_drift = float(np.sqrt((centroid_x - cx)**2 + (centroid_y - cy)**2)) / max(w, h)
        else:
            center_drift = 0.5
    else:
        center_drift = 0.5

    # ── Fourier tremor frequency ──────────────────────────────────────────
    tremor_freq = _tremor_frequency(gray)

    return {
        "tremor_amplitude":  round(tremor_amp,    4),
        "line_smoothness":   round(smoothness,     4),
        "tightness_cv":      round(tightness_cv,   4),
        "ink_coverage":      round(coverage,        4),
        "center_drift":      round(center_drift,    4),
        "tremor_frequency":  round(tremor_freq,     4),
        "n_contours":        float(len(contours)),
    }


def load_handwriting_dataset(hw_dir: str):
    """
    Load all spiral images. Expects subdirs: healthy/ and parkinson/.
    Returns arrays X (N, H, W, 1), y (N,) binary labels.
    """
    hw_dir = Path(hw_dir)
    images, labels = [], []

    for label_name, label_val in [("healthy", 0), ("parkinson", 1)]:
        label_dir = hw_dir / label_name
        if not label_dir.exists():
            # Try flat structure
            for img_path in sorted(hw_dir.glob("*.png")) + sorted(hw_dir.glob("*.jpg")):
                try:
                    img = load_and_preprocess(str(img_path))
                    images.append(img)
                    labels.append(0)
                except Exception:
                    pass
            break

        for subdir in [label_dir, label_dir / "train", label_dir / "test"]:
            if subdir.exists():
                for img_path in sorted(subdir.glob("*.png")) + sorted(subdir.glob("*.jpg")):
                    try:
                        img = load_and_preprocess(str(img_path))
                        images.append(img)
                        labels.append(label_val)
                    except Exception as e:
                        print(f"  [SKIP] {img_path.name}: {e}")

    if not images:
        return np.empty((0,)), np.empty((0,))

    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


# ── Internal helpers ──────────────────────────────────────────────────────
def _compute_tremor_amplitude(gray: np.ndarray, cx: int, cy: int) -> float:
    """
    For pixels on the drawing, compute radial distance from center
    vs ideal spiral distance. Std of residuals = tremor amplitude.
    """
    ys, xs = np.where(gray < 128)
    if len(xs) < 10:
        return 0.0
    # Sample up to 1000 points
    idx = np.random.choice(len(xs), min(1000, len(xs)), replace=False)
    xs_s, ys_s = xs[idx] - cx, ys[idx] - cy
    r_actual  = np.sqrt(xs_s**2 + ys_s**2)
    theta     = np.arctan2(ys_s, xs_s) % (2 * np.pi)
    # Ideal spiral: r proportional to theta
    r_max = np.max(r_actual) + 1e-9
    r_ideal = (theta / (2 * np.pi)) * r_max
    residuals = r_actual - r_ideal
    return float(np.std(residuals) / (r_max + 1e-9))


def _compute_smoothness(contours) -> float:
    """Low smoothness score = rougher line = more dyskinesia."""
    if not contours:
        return 0.0
    longest = max(contours, key=len)
    if len(longest) < 3:
        return 0.0
    pts = longest.squeeze().astype(float)
    if pts.ndim < 2:
        return 0.0
    dx = np.diff(pts[:, 0])
    dy = np.diff(pts[:, 1])
    angles = np.arctan2(dy, dx)
    angle_changes = np.abs(np.diff(angles))
    return float(1.0 / (np.mean(angle_changes) + 1e-3))


def _compute_tightness(gray: np.ndarray, cx: int, cy: int) -> float:
    """
    Coefficient of variation of radial sampling at multiple angles.
    High CV = uneven spiral spacing.
    """
    ys, xs = np.where(gray < 128)
    if len(xs) < 20:
        return 0.0
    radii = []
    for angle in np.linspace(0, 2*np.pi, 36):
        sector = np.abs(np.arctan2(ys - cy, xs - cx) - angle) < 0.2
        if sector.sum() > 0:
            r = np.sqrt((xs[sector]-cx)**2 + (ys[sector]-cy)**2)
            radii.append(np.mean(r))
    if not radii:
        return 0.0
    radii = np.array(radii)
    return float(np.std(radii) / (np.mean(radii) + 1e-9))


def _tremor_frequency(gray: np.ndarray) -> float:
    """Estimate dominant tremor frequency via row-wise FFT."""
    try:
        signal = gray.mean(axis=1).astype(float)
        fft_mag = np.abs(np.fft.rfft(signal - signal.mean()))
        freqs   = np.fft.rfftfreq(len(signal))
        if len(fft_mag) < 2:
            return 0.0
        dominant_idx = np.argmax(fft_mag[1:]) + 1
        return float(freqs[dominant_idx] * 100)   # scale to ~Hz
    except Exception:
        return 0.0


def _empty_features() -> dict:
    return {k: 0.0 for k in [
        "tremor_amplitude", "line_smoothness", "tightness_cv",
        "ink_coverage", "center_drift", "tremor_frequency", "n_contours"
    ]}
