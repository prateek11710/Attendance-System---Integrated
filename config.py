
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
# Arduino configuration
ARDUINO_PORT = "COM5"
ARDUINO_BAUD_RATE = 9600

# Camera configuration
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# Mask detection configuration
MODEL_PATH = str(BASE_DIR.parent / "mask_detector" / "trained.onnx")
SCALING_MODE = "0_1"
CONFIDENCE_THRESHOLD = 40.0

# OCR configuration
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Gate configuration
GATE_OPEN_COMMAND = "O"
GATE_CLOSE_COMMAND = "C"
