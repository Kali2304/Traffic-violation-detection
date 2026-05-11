"""
Configuration file for Traffic Violation Detection System
Contains all parameters and settings for the project
"""

import os
from pathlib import Path

# ======================== PATH CONFIGURATIONS ========================
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

INPUT_VIDEO_DIR = DATA_DIR / "input_videos"
OUTPUT_VIDEO_DIR = DATA_DIR / "output_videos"
VIOLATION_DIR = DATA_DIR / "violations"

# Create directories if they don't exist
for directory in [INPUT_VIDEO_DIR, OUTPUT_VIDEO_DIR, VIOLATION_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ======================== MODEL CONFIGURATIONS ========================
# YOLO model paths
YOLO_VEHICLE_MODEL = MODEL_DIR / "yolov8n.pt"  # Pre-trained model
YOLO_HELMET_MODEL = MODEL_DIR/ "helmet_model.pt"  # Custom trained model

# Model confidence thresholds
VEHICLE_CONFIDENCE = 0.5  # Minimum confidence for vehicle detection
HELMET_CONFIDENCE = 0.6   # Minimum confidence for helmet detection
SIGNAL_CONFIDENCE = 0.7   # Minimum confidence for traffic light detection

# ======================== DETECTION CLASSES ========================
# COCO dataset class indices
VEHICLE_CLASSES = [0, 1, 2, 3, 4, 5]

CLASS_NAMES = {
    0: "Bike",
    1: "Bus",
    2: "Truck",
    3: "Auto-Rickshaw",
    4: "Car",
    5: "Tempo"
}


TRAFFIC_LIGHT_CLASS = 9  # Traffic light in COCO dataset
PERSON_CLASS = 0         # Person in COCO dataset

# Custom helmet detection classes
HELMET_CLASSES = {
    'helmet': 0,
    'no-helmet': 1,
    'motorcycle': 2,
    'person': 3
}

# ======================== VIDEO PROCESSING ========================
# Frame processing
FRAME_SKIP = 2  # Process every Nth frame (1 = process all frames)
VIDEO_FPS = 30  # Output video FPS
RESIZE_WIDTH = 1280  # Resize frame width (None = keep original)
RESIZE_HEIGHT = 720  # Resize frame height (None = keep original)

# ======================== VIOLATION DETECTION LOGIC ========================
# Red Light Violation
STOP_LINE_Y = 400  # Y-coordinate of virtual stop line (adjust per video)
STOP_LINE_BUFFER = 50  # Pixels buffer before stop line
RED_LIGHT_STATES = ['red']  # Traffic light states considered as red

# Helmet Violation
HELMET_CHECK_DISTANCE = 100  # Max distance (pixels) between bike and rider
MIN_BIKE_SIZE = 2000  # Minimum bounding box area for bike detection

# ======================== VISUALIZATION SETTINGS ========================
# Bounding box colors (BGR format)
COLOR_HELMET = (0, 255, 0)      # Green
COLOR_NO_HELMET = (0, 0, 255)   # Red
COLOR_VIOLATION = (0, 0, 255)   # Red
COLOR_VEHICLE = (255, 0, 0)     # Blue
COLOR_STOP_LINE = (0, 255, 255) # Yellow
COLOR_SIGNAL_RED = (0, 0, 255)  # Red
COLOR_SIGNAL_GREEN = (0, 255, 0)# Green

# Box thickness
BOX_THICKNESS = 2
LINE_THICKNESS = 3

# Font settings
FONT = 0  # cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# ======================== LOGGING SETTINGS ========================
LOG_FILE = DATA_DIR / "violations_log.csv"
SAVE_VIOLATION_IMAGES = True  # Save screenshots of violations
VIOLATION_IMAGE_FORMAT = "jpg"

# Log columns
LOG_COLUMNS = ['timestamp', 'frame_number', 'violation_type', 
               'confidence', 'location', 'image_path']

# ======================== PRIVACY & DISCLAIMER ========================
DISCLAIMER_TEXT = """
ACADEMIC PROJECT DISCLAIMER:
This is a computer vision research project for educational purposes only.
- Not intended for real-world law enforcement
- No personal data is stored or transmitted
- All detection is performed locally
- Videos should be used with proper consent
"""

# Display disclaimer on output
SHOW_DISCLAIMER = True

# ======================== ADVANCED SETTINGS ========================
# GPU/CPU selection
USE_GPU = True  # Set to False to use CPU only

# Tracking settings (for future enhancement)
ENABLE_TRACKING = False  # Use object tracking for better accuracy
TRACKER_TYPE = "bytetrack"  # Options: bytetrack, botsort

# Debug mode
DEBUG_MODE = False  # Show additional debug information
SAVE_DEBUG_FRAMES = False  # Save frames for debugging
LOG_FILE = "data/violations/violations_log.csv"

LOG_COLUMNS = [
    "timestamp",
    "frame_number",
    "violation_type",
    "confidence",
    "location",
    "image_path"
]
