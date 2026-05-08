"""
preprocessing/gait_features.py
───────────────────────────────
Extracts walking-pattern features from gait sensor CSV/TXT files
and prepares fixed-shape sequences for LSTM input.

Key fix: always outputs exactly 16 sensor channels (L1-L8, R1-R8)
regardless of whether the source file has 16, 17, 18, or 19 columns.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import GAIT_SENSOR_COLS, LSTM_TIMESTEPS

# Fixed sensor layout — always L1-L8 + R1-R8, never Total_L/Total_R
FIXED_L_COLS = [f"L{i}" for i in range(1, 9)]
FIXED_R_COLS = [f"R{i}" for i in range(1, 9)]
FIXED_SENSOR_COLS = FIXED_L_COLS + FIXED_R_COLS
N_SENSORS = 16   # hard-coded — all sequences will be (T, 16)


# ── PD label detection ────────────────────────────────────────────────────
def _is_pd_file(stem: str) -> int:
    """
    Return 1 if filename indicates a Parkinson's patient, 0 for control.
    Handles PhysioNet naming (GaPt, SiPt, GcPt) and synthetic (Pt_).
    """
    s = stem.lower()
    # PhysioNet patterns: GaPt01, SiPt03, GcPt01
    if "pt" in s:
        return 1
    # Synthetic pattern: Pt_001
    if s.startswith("pt"):
        return 1
    # parkinson in name
    if "parkinson" in s or "pd" in s:
        return 1
    return 0   # GaCo, SiCo, GcCo, Co_ → control


# ── Load a single gait file ───────────────────────────────────────────────
def load_gait_file(filepath: str) -> pd.DataFrame:
    """Load a gait CSV/TXT file. Returns DataFrame with named columns."""
    path = Path(filepath)

    # Try whitespace-delimited first (PhysioNet format)
    try:
        df = pd.read_csv(filepath, sep=r"\s+", header=None, engine="python")
    except Exception:
        df = pd.read_csv(filepath)

    if df.shape[1] == 1:
        # Try comma
        df = pd.read_csv(filepath)

    # Assign column names based on column count
    n = df.shape[1]
    if n >= 19:
        # Time, L1-L8, R1-R8, Total_L, Total_R  (PhysioNet full)
        cols = (["Time"]
                + [f"L{i}" for i in range(1, 9)]
                + [f"R{i}" for i in range(1, 9)]
                + ["Total_L", "Total_R"])
        df.columns = cols[:n]
    elif n == 17:
        # Time + 16 sensors
        cols = ["Time"] + FIXED_SENSOR_COLS
        df.columns = cols
    elif n == 16:
        # 16 sensors, no Time column
        df.columns = FIXED_SENSOR_COLS
    elif n >= 1 and not any(str(c).replace('.','').replace('-','').isdigit() is False
                             for c in df.iloc[0]):
        # All numeric, no header → assign generically
        cols = [f"C{i}" for i in range(n)]
        df.columns = cols
    else:
        # Has string header already
        df.columns = df.columns.str.strip()

    # Drop non-numeric columns (e.g. if header row was read as data)
    for col in df.columns:
        try:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        except Exception:
            pass
    df = df.dropna(how="all").reset_index(drop=True)

    return df


def extract_gait_features(df: pd.DataFrame) -> dict:
    """Compute biomechanical features. Returns dict of scalars."""
    l_cols = [c for c in df.columns if c in FIXED_L_COLS]
    r_cols = [c for c in df.columns if c in FIXED_R_COLS]

    if not l_cols or not r_cols:
        return _empty_features()

    total_L = df[l_cols].sum(axis=1).values.astype(float)
    total_R = df[r_cols].sum(axis=1).values.astype(float)
    total   = total_L + total_R

    dt      = _estimate_dt(df)
    l_peaks = _find_peaks(total_L)
    r_peaks = _find_peaks(total_R)

    l_intervals = np.diff(l_peaks) * dt if len(l_peaks) > 1 else np.array([1.0])
    r_intervals = np.diff(r_peaks) * dt if len(r_peaks) > 1 else np.array([1.0])
    all_intervals = np.concatenate([l_intervals, r_intervals])

    stride_time_mean  = float(np.mean(all_intervals))
    stride_time_std   = float(np.std(all_intervals))
    cadence           = float(60.0 / (stride_time_mean + 1e-9))
    stride_variability = float(stride_time_std / (stride_time_mean + 1e-9))
    freezing_index    = _freezing_index(total, sr=max(1, int(1.0 / (dt + 1e-9))))

    threshold  = np.percentile(total, 20)
    stance_pct = float(np.mean(total > threshold) * 100)
    swing_pct  = 100.0 - stance_pct
    asymmetry  = float(np.abs(np.mean(total_L) - np.mean(total_R)) /
                       (np.mean(total) + 1e-9))
    force_mean = float(np.mean(total))
    force_std  = float(np.std(total))
    force_cv   = float(force_std / (force_mean + 1e-9))

    return {
        "stride_time_mean":   stride_time_mean,
        "stride_time_std":    stride_time_std,
        "cadence":            cadence,
        "stride_variability": stride_variability,
        "freezing_index":     freezing_index,
        "stance_pct":         stance_pct,
        "swing_pct":          swing_pct,
        "asymmetry":          asymmetry,
        "force_mean":         force_mean,
        "force_std":          force_std,
        "force_cv":           force_cv,
        "n_strides":          float(len(all_intervals)),
    }


def gait_to_sequence(df: pd.DataFrame, timesteps: int = LSTM_TIMESTEPS) -> np.ndarray:
    """
    Convert gait DataFrame → fixed-shape array (timesteps, N_SENSORS=16).
    Always uses exactly L1-L8 + R1-R8 columns, ignoring Total_L/Total_R.
    If named columns unavailable, falls back to first 16 numeric columns.
    """
    # 1. Select exactly 16 sensor columns
    named = [c for c in FIXED_SENSOR_COLS if c in df.columns]
    if len(named) == N_SENSORS:
        data = df[named].values.astype(np.float32)
    else:
        # Fallback: pick first N_SENSORS numeric columns that are not "Time"
        num_cols = [c for c in df.columns
                    if c != "Time" and c not in ("Total_L", "Total_R")]
        num_cols = num_cols[:N_SENSORS]
        data = df[num_cols].values.astype(np.float32)

        # Pad columns if still short
        if data.shape[1] < N_SENSORS:
            pad = np.zeros((len(data), N_SENSORS - data.shape[1]), dtype=np.float32)
            data = np.hstack([data, pad])

    # Guarantee exactly N_SENSORS columns
    data = data[:, :N_SENSORS]

    # 2. Per-sensor normalisation
    col_std = data.std(axis=0)
    col_std[col_std < 1e-9] = 1.0
    data = (data - data.mean(axis=0)) / col_std

    # 3. Fix timestep dimension
    if len(data) >= timesteps:
        start = (len(data) - timesteps) // 2
        data  = data[start:start + timesteps]
    else:
        pad  = np.zeros((timesteps - len(data), N_SENSORS), dtype=np.float32)
        data = np.vstack([data, pad])

    assert data.shape == (timesteps, N_SENSORS), \
        f"Unexpected shape {data.shape}, expected ({timesteps}, {N_SENSORS})"
    return data.astype(np.float32)


def load_gait_dataset(gait_dir: str):
    """
    Load all gait files in gait_dir.
    Returns:
        sequences : np.ndarray  shape (N, timesteps, N_SENSORS=16)
        labels    : np.ndarray  shape (N,)  — 0=control, 1=PD
        feature_list : list of dicts
    """
    gait_dir = Path(gait_dir)
    sequences, labels, feature_list = [], [], []

    all_files = sorted(gait_dir.glob("*.txt")) + sorted(gait_dir.glob("*.csv"))
    if not all_files:
        print(f"  ⚠ No gait files found in {gait_dir}")
        return np.empty((0,)), np.empty((0,)), []

    skipped = 0
    for fpath in all_files:
        try:
            df   = load_gait_file(str(fpath))
            seq  = gait_to_sequence(df)          # always (50, 16)
            feat = extract_gait_features(df)
            label = _is_pd_file(fpath.stem)

            sequences.append(seq)
            labels.append(label)
            feature_list.append(feat)
        except Exception as e:
            skipped += 1
            # Only print first few skip messages to avoid spamming
            if skipped <= 5:
                print(f"  [SKIP] {fpath.name}: {e}")

    if skipped > 5:
        print(f"  [SKIP] ... and {skipped - 5} more files skipped")

    if not sequences:
        return np.empty((0,)), np.empty((0,)), []

    X = np.array(sequences, dtype=np.float32)   # (N, 50, 16)
    y = np.array(labels,    dtype=np.int32)

    pd_n  = int(y.sum())
    co_n  = len(y) - pd_n
    print(f"  Loaded {len(X)} gait sequences — {pd_n} PD, {co_n} controls  "
          f"| shape: {X.shape}")
    return X, y, feature_list


# ── Helpers ───────────────────────────────────────────────────────────────
def _estimate_dt(df: pd.DataFrame) -> float:
    if "Time" in df.columns and len(df) > 1:
        diffs = np.diff(df["Time"].values.astype(float))
        diffs = diffs[diffs > 0]
        return float(np.median(diffs)) if len(diffs) else 0.01
    return 0.01


def _find_peaks(signal: np.ndarray, min_dist: int = 50) -> np.ndarray:
    peaks = []
    for i in range(1, len(signal) - 1):
        if signal[i] > signal[i-1] and signal[i] > signal[i+1]:
            if not peaks or (i - peaks[-1]) >= min_dist:
                peaks.append(i)
    return np.array(peaks)


def _freezing_index(total_force: np.ndarray, sr: int = 100) -> float:
    try:
        from scipy import signal as sp_signal
        sr = max(sr, 2)
        nperseg = min(256, len(total_force) // 2)
        if nperseg < 4:
            return 1.0
        freqs, psd = sp_signal.welch(total_force, fs=sr, nperseg=nperseg)
        loco  = psd[(freqs >= 0.5) & (freqs < 3)].sum()
        freeze = psd[(freqs >= 3) & (freqs < 8)].sum()
        return float(freeze / (loco + 1e-9))
    except Exception:
        return 1.0


def _empty_features() -> dict:
    return {k: 0.0 for k in [
        "stride_time_mean", "stride_time_std", "cadence", "stride_variability",
        "freezing_index", "stance_pct", "swing_pct", "asymmetry",
        "force_mean", "force_std", "force_cv", "n_strides"
    ]}