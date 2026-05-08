import joblib
import os
from pathlib import Path
import warnings
from sklearn.exceptions import InconsistentVersionWarning

# Suppress the warning during loading so we can re-save it
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

# Define path
BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models" / "saved"
scaler_path = MODELS_DIR / "voice_scaler.pkl"

if scaler_path.exists():
    print(f"Loading scaler from {scaler_path}...")
    try:
        scaler = joblib.load(scaler_path)
        print(f"Successfully loaded {type(scaler)}")
        
        # Re-save it with the current scikit-learn version
        print(f"Re-saving scaler to {scaler_path}...")
        joblib.dump(scaler, scaler_path)
        print("Done! The scaler has been updated to the current scikit-learn version.")
    except Exception as e:
        print(f"Error during processing: {e}")
else:
    print(f"Scaler not found at {scaler_path}")
    # List directory to be sure
    if MODELS_DIR.exists():
        print(f"Contents of {MODELS_DIR}: {os.listdir(MODELS_DIR)}")
    else:
        print(f"MODELS_DIR {MODELS_DIR} does not exist.")
