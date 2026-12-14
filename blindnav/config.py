"""Central settings. Everything tunable lives here so scripts, API and tests agree."""
import os

# --- Model -----------------------------------------------------------------------------
# Default is the pretrained COCO model (fallback). After cloud training, point this at your
# fine-tuned weights, e.g. set BLINDNAV_MODEL=models/best.pt (or an exported OpenVINO folder).
MODEL_PATH = os.getenv("BLINDNAV_MODEL", "yolov8n.pt")
CONF_THRESHOLD = float(os.getenv("BLINDNAV_CONF", "0.4"))

# --- Indoor-only scope -------------------------------------------------------------------
# Class names are matched against the model's own names, so both the pretrained COCO model
# ("dining table", "tv", ...) and the fine-tuned model ("table", "door", ...) work.
# Only people move toward the user indoors, so only they get "approaching" alerts.
MOVING_CLASSES = {"person"}
# Fixed obstacles: announced only when close (the USER is moving, so "approaching" is wrong).
STATIC_CLASSES = {
    "chair", "table", "dining table", "couch", "door", "whiteboard",
    "backpack", "trash_can", "tv", "potted plant",
}
HAZARD_CLASSES = MOVING_CLASSES | STATIC_CLASSES

# Friendlier words for speech.
SPOKEN_NAMES = {
    "dining table": "table",
    "tv": "screen",
    "potted plant": "plant",
    "trash_can": "trash can",
}

# --- Spatial / alert thresholds ----------------------------------------------------------
MAX_RANGE_M = 5.0              # iPhone LiDAR is reliable to roughly 5 m
NEAR_RANGE_M = 2.0             # moving objects closer than this are announced
STATIC_ALERT_RANGE_M = 2.5     # fixed obstacles closer than this are announced
APPROACH_SPEED_MPS = 0.4       # closing speed that counts as "approaching"
HISTORY_LEN = 8                # depth samples kept per track
MIN_HISTORY_SAMPLES = 4
MIN_HISTORY_SECONDS = 0.3
SPEAK_COOLDOWN_S = 3.0         # don't repeat the same alert too fast
DEFAULT_HFOV_DEG = 65.0        # used when camera intrinsics are unavailable (API / photos)
FLIP_FRONT_CAMERA = True       # mirror correction for the TrueDepth (front) camera
