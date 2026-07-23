"""Central configuration for the local face-recognition application."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
PREDICTOR_PATH = MODELS_DIR / "shape_predictor_5_face_landmarks.dat"
EMBEDDING_MODEL_PATH = MODELS_DIR / "dlib_face_recognition_resnet_model_v1.dat"
IDENTITIES_PATH = DATA_DIR / "identities.json"

CAMERA_INDEX = 0
# Keep a clear preview while the recognition worker analyzes reduced frames.
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30
CAMERA_FOURCC = "MJPG"
FRAME_SCALE = 0.5
DETECTION_INTERVAL = 3
DETECTOR_UPSAMPLE = 0

ENROLLMENT_REQUIRED_SAMPLES = 12
MIN_FACE_SIZE_PX = 70
MIN_BLUR_VARIANCE = 45.0
MATCH_THRESHOLD = 0.55
# A stricter threshold used only to stop accidental enrollment of the same face
# under a second label. Use --allow-similar-face only for a deliberate override.
DUPLICATE_FACE_THRESHOLD = 0.45
WINDOW_NAME = "Face Recognition System"
