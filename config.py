import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
from dotenv import load_dotenv
load_dotenv()
# ── Load .env file if present (before reading env vars) ──────────────────────
_env_path = os.path.join(BASE_DIR, ".env")
if os.path.exists(_env_path):
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _k, _v = _line.split("=", 1)
                os.environ.setdefault(_k.strip(), _v.strip())

# ── Paths ────────────────────────────────────────────────────────────────────
DATA_DIR          = os.path.join(BASE_DIR, "data")
VOICE_DIR         = os.path.join(DATA_DIR, "voice")
GAIT_DIR          = os.path.join(DATA_DIR, "gait")
HANDWRITING_DIR   = os.path.join(DATA_DIR, "handwriting")
PROCESSED_DIR     = os.path.join(DATA_DIR, "processed")
MODELS_DIR        = os.path.join(BASE_DIR, "models", "saved")
UPLOAD_FOLDER     = os.path.join(BASE_DIR, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(MODELS_DIR,    exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# ── Model Hyperparameters ────────────────────────────────────────────────────
VOICE_EMBEDDING_DIM       = 128
GAIT_EMBEDDING_DIM        = 128
HANDWRITING_EMBEDDING_DIM = 128
FUSION_HIDDEN             = 256
NUM_RISK_CLASSES          = 3   # 0=Slow, 1=Moderate, 2=Fast

LSTM_TIMESTEPS   = 50
LSTM_HIDDEN      = 128
LSTM_LAYERS      = 2

CNN_IMAGE_SIZE   = (128, 128)
BATCH_SIZE       = 32
EPOCHS           = 50
LEARNING_RATE    = 1e-3

# ── Voice features (from UCI dataset columns) ────────────────────────────────
VOICE_FEATURE_COLS = [
    "Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP",
    "Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "Shimmer:APQ11", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "PPE"
]
VOICE_TARGET_COLS = ["motor_UPDRS", "total_UPDRS"]

# ── Gait features ────────────────────────────────────────────────────────────
GAIT_SENSOR_COLS = [f"L{i}" for i in range(1, 9)] + [f"R{i}" for i in range(1, 9)]

# ── Patient metadata ─────────────────────────────────────────────────────────
PATIENT_META_COLS = ["age", "sex", "disease_duration_years", "on_medication"]

# ── Risk labels ──────────────────────────────────────────────────────────────
RISK_LABELS = {0: "Slow", 1: "Moderate", 2: "Fast"}
RISK_COLORS = {0: "#27ae60", 1: "#f39c12", 2: "#e74c3c"}

# ── Gemini ───────────────────────────────────────────────────────────────────
GEMINI_API_KEY  = os.getenv("GEMINI_API_KEY", "AIzaSyB7DjzJTBQbs16qx1qBa6en_sJ3ZVfFON8")
GEMINI_MODEL    = "gemini-2.5-flash"

# ── Flask ────────────────────────────────────────────────────────────────────
SECRET_KEY           = os.getenv("SECRET_KEY", "park-secret-key-2024")
MAX_CONTENT_LENGTH   = 50 * 1024 * 1024   # 50 MB
ALLOWED_AUDIO_EXT    = {"wav", "mp3", "ogg", "flac"}
ALLOWED_IMAGE_EXT    = {"png", "jpg", "jpeg"}
ALLOWED_CSV_EXT      = {"csv", "txt"}
