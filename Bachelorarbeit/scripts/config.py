# Konfigurationsdatei fuer OCR Pipeline
# Alle Pfade und Parameter an einer Stelle

from pathlib import Path

# Input/Output Pfade
IMAGES_DIR = Path("../data/test/images")
LABELS_CSV = Path("../data/test/labels.csv")
YOLO_WEIGHTS = Path("../weights/yolov8_plate.pt")

OUT_ROOT = Path("../outputs")
OUT_YOLO = OUT_ROOT / "01_yolo"
OUT_PREP = OUT_ROOT / "02_preproc" 
OUT_TESS = OUT_ROOT / "03_ocr_tesseract"
OUT_EASY = OUT_ROOT / "04_ocr_easyocr"
OUT_EVAL = OUT_ROOT / "05_eval"

# YOLO Detection
YOLO_CONF = 0.30
BBOX_MARGIN_FRAC = 0.02

# Preprocessing
CUT_EU_BAND = True
EU_BAND_CUT_FRAC = 0.085
EU_BAND_MIN_WIDTH = 150

# OCR
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_REGEX = r"^(?=.*\d)[A-Z0-9]{4,10}$"

# Preprocessing Szenarien
SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]

EASY_VARIANTS = [
    ("E0_base", "S0"),
    ("E1_clahe", "S1"),
    ("E2_bilateral", "S2"),
    ("E3_gamma07", "S3"),
    ("E4_gamma14", "S4"),
]