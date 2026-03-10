# config.py
# Backend configuration

from pathlib import Path

class Config:
    # Model settings
    MODEL_PATH = Path("../models/model_v0.1.0.pt")
    MODEL_NAME = "resnet18"
    MODEL_VERSION = "v0.1.0"
    NUM_CLASSES = 2

    # File upload settings
    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB in bytes
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

    # Inference settings
    DEVICE = "cuda"  # Will auto-detect in inference.py
    IMAGE_SIZE = (224, 224)

    # Database
    DB_PATH = "audit.db"

    # Confidence thresholds
    HIGH_CONFIDENCE = 0.85
    LOW_CONFIDENCE = 0.65
