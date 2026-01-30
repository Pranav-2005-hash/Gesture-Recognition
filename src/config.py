import os

# Base paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw", "Indian")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Sequence settings
SEQUENCE_LENGTH = 1

# Training settings
BATCH_SIZE = 32
EPOCHS = 50

# These will be filled dynamically from folder names
CLASS_NAMES = None
NUM_CLASSES = None
