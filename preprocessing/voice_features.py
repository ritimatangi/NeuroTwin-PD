"""
preprocessing/voice_features.py
────────────────────────────────
Extracts voice biomarkers from:
  - Audio files (WAV/MP3) using Librosa
  - Pre-computed CSV rows (UCI Telemonitoring format)
"""

import numpy as np
import pandas as pd
import librosa
import librosa.feature
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import VOICE_FEATURE_COLS, CNN_IMAGE_SIZE


# ── Audio → Feature Vector ────────────────────────────────────────────────
def extract_voice_features_from_audio(audio_path: str) -> dict:
    """
    Load an audio file and extract Parkinson's-relevant voice features.
    Returns a dict matching UCI Telemonitoring column names.
    """
    y, sr = librosa.load(audio_path, sr=22050, mono=True)

    # Fundamental frequency (F0) via YIN
    f0 = librosa.yin(y, fmin=75, fmax=400)
    f0_voiced = f0[f0 > 0]

    # Jitter: cycle-to-cycle variation in F0
    if len(f0_voiced) > 1:
        periods = 1.0 / (f0_voiced + 1e-9)
        jitter_abs = np.mean(np.abs(np.diff(periods)))
        jitter_pct = jitter_abs / np.mean(periods) * 100
        jitter_rap = _rap(periods)
        jitter_ppq5 = _ppq(periods, 5)
    else:
        jitter_abs = jitter_pct = jitter_rap = jitter_ppq5 = 0.0

    # Shimmer: amplitude variation
    rms = librosa.feature.rms(y=y)[0]
    if len(rms) > 1:
        shimmer = np.mean(np.abs(np.diff(rms))) / (np.mean(rms) + 1e-9)
        shimmer_db = 20 * np.log10(1 + shimmer + 1e-9)
        shimmer_apq3 = _apq(rms, 3)
        shimmer_apq5 = _apq(rms, 5)
        shimmer_apq11 = _apq(rms, 11)
    else:
        shimmer = shimmer_db = shimmer_apq3 = shimmer_apq5 = shimmer_apq11 = 0.0

    # NHR / HNR
    harmonic, percussive = librosa.effects.hpss(y)
    hnr = _compute_hnr(harmonic, percussive)
    nhr = 1.0 / (hnr + 1e-9) if hnr > 0 else 1.0

    # RPDE — Recurrence Period Density Entropy
    rpde = _rpde(y[:sr])  # use 1 second

    # DFA — Detrended Fluctuation Analysis
    dfa = _dfa(y)

    # PPE — Pitch Period Entropy
    ppe = _ppe(f0_voiced) if len(f0_voiced) > 10 else 0.2

    return {
        "Jitter(%)":     round(float(jitter_pct),   5),
        "Jitter(Abs)":   round(float(jitter_abs),   6),
        "Jitter:RAP":    round(float(jitter_rap),   5),
        "Jitter:PPQ5":   round(float(jitter_ppq5),  5),
        "Jitter:DDP":    round(float(jitter_rap * 3), 5),
        "Shimmer":       round(float(shimmer),       5),
        "Shimmer(dB)":   round(float(shimmer_db),    3),
        "Shimmer:APQ3":  round(float(shimmer_apq3),  5),
        "Shimmer:APQ5":  round(float(shimmer_apq5),  5),
        "Shimmer:APQ11": round(float(shimmer_apq11), 5),
        "Shimmer:DDA":   round(float(shimmer_apq3 * 3), 5),
        "NHR":           round(float(nhr),  5),
        "HNR":           round(float(hnr),  3),
        "RPDE":          round(float(rpde), 6),
        "DFA":           round(float(dfa),  6),
        "PPE":           round(float(ppe),  6),
    }


def extract_mfcc_spectrogram(audio_path: str, img_size=CNN_IMAGE_SIZE) -> np.ndarray:
    """
    Convert audio to Mel-spectrogram image (H×W×1) for CNN input.
    """
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    # Resize to fixed size
    import cv2
    mel_norm = ((mel_db - mel_db.min()) / (mel_db.max() - mel_db.min() + 1e-9) * 255).astype(np.uint8)
    mel_resized = cv2.resize(mel_norm, img_size)
    return mel_resized[..., np.newaxis]   # (H, W, 1)


# ── CSV Row → Feature Array ───────────────────────────────────────────────
def csv_row_to_feature_vector(row: pd.Series) -> np.ndarray:
    """Extract numeric feature vector from a UCI CSV row."""
    return row[VOICE_FEATURE_COLS].values.astype(np.float32)


def load_voice_dataset(csv_path: str):
    """
    Load UCI Telemonitoring CSV.
    Returns X (features), y_motor, y_total, patient_ids.
    """
    df = pd.read_csv(csv_path)

    # Normalise column names (dataset sometimes uses different casing)
    df.columns = df.columns.str.strip()

    X        = df[VOICE_FEATURE_COLS].values.astype(np.float32)
    y_motor  = df["motor_UPDRS"].values.astype(np.float32)
    y_total  = df["total_UPDRS"].values.astype(np.float32)
    pids     = df["subject#"].values if "subject#" in df.columns else np.arange(len(df))

    return X, y_motor, y_total, pids


# ── Internal DSP helpers ──────────────────────────────────────────────────
def _rap(periods, N=3):
    rap = []
    for i in range(N, len(periods) - N):
        window = periods[i-N:i+N+1]
        rap.append(abs(periods[i] - np.mean(window)))
    return float(np.mean(rap)) / (np.mean(periods) + 1e-9) if rap else 0.0


def _ppq(periods, Q=5):
    ppq = []
    half = Q // 2
    for i in range(half, len(periods) - half):
        window = periods[i-half:i+half+1]
        ppq.append(abs(periods[i] - np.mean(window)))
    return float(np.mean(ppq)) / (np.mean(periods) + 1e-9) if ppq else 0.0


def _apq(amp, Q):
    half = Q // 2
    apq = []
    for i in range(half, len(amp) - half):
        window = amp[i-half:i+half+1]
        apq.append(abs(amp[i] - np.mean(window)))
    return float(np.mean(apq)) / (np.mean(amp) + 1e-9) if apq else 0.0


def _compute_hnr(harmonic, percussive):
    h_power = np.sum(harmonic ** 2) + 1e-9
    p_power = np.sum(percussive ** 2) + 1e-9
    return 10 * np.log10(h_power / p_power)


def _rpde(signal, m=3, tau=1, eps=0.1):
    """Simplified RPDE estimation — uses a short downsampled segment to stay fast."""
    try:
        # Subsample to at most 300 points to avoid O(N²) blowup
        sig = signal[::max(1, len(signal) // 300)][:300]
        N = len(sig)
        if N < m:
            return 0.5
        rp = np.zeros((N - (m-1)*tau, N - (m-1)*tau))
        for i in range(rp.shape[0]):
            xi = np.array([sig[i + k*tau] for k in range(m)])
            for j in range(rp.shape[1]):
                xj = np.array([sig[j + k*tau] for k in range(m)])
                rp[i, j] = 1 if np.linalg.norm(xi - xj) < eps else 0
        p = rp.sum(axis=1)
        p = p[p > 0] / rp.shape[1]
        return float(-np.sum(p * np.log(p + 1e-9)))
    except Exception:
        return 0.5


def _dfa(signal, min_box=4, max_box=64):
    """Detrended Fluctuation Analysis."""
    try:
        y = np.cumsum(signal - np.mean(signal))
        scales, flucts = [], []
        for box in np.unique(np.logspace(np.log10(min_box), np.log10(max_box), 20).astype(int)):
            n = len(y) // box
            if n < 2:
                continue
            segments = y[:n*box].reshape(n, box)
            x = np.arange(box)
            detrended = [segments[i] - np.polyval(np.polyfit(x, segments[i], 1), x) for i in range(n)]
            flucts.append(np.sqrt(np.mean([np.mean(d**2) for d in detrended])))
            scales.append(box)
        if len(scales) < 2:
            return 0.7
        alpha = np.polyfit(np.log(scales), np.log(flucts), 1)[0]
        return float(np.clip(alpha, 0.3, 1.2))
    except Exception:
        return 0.7


def _ppe(f0_voiced):
    """Pitch Period Entropy."""
    try:
        periods = 1.0 / (f0_voiced + 1e-9)
        log_periods = np.log(periods + 1e-9)
        # Discretize into bins
        hist, _ = np.histogram(log_periods, bins=30, density=True)
        hist = hist[hist > 0]
        return float(-np.sum(hist * np.log(hist + 1e-9)) / np.log(len(hist) + 1))
    except Exception:
        return 0.2
