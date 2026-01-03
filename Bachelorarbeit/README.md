# Automatische Kennzeichenerkennung mit Deep Learning

Bachelorarbeit: Vergleich von YOLO, Tesseract und EasyOCR für deutsche Kfz-Kennzeichen

## Uebersicht

Dieses Projekt implementiert eine vollstaendige Pipeline zur automatischen Erkennung deutscher Kfz-Kennzeichen:

1. **YOLO-basierte Detektion** - Lokalisierung der Kennzeichen im Bild
2. **Intelligentes Preprocessing** - 7 verschiedene Szenarien zur Bildoptimierung
3. **OCR mit Tesseract** - Klassische OCR-Engine mit Post-Correction
4. **OCR mit EasyOCR** - Deep Learning-basierte OCR mit 5 Varianten
5. **Evaluation & Visualisierung** - Umfassende Metriken und Vergleiche

## Hauptergebnisse

| Metrik | Tesseract | EasyOCR | Gewinner |
|--------|-----------|---------|----------|
| **Plate Accuracy** | **87.5%** | 75.0% | Tesseract |
| **Zeichenaehnlichkeit** | **97.72%** | 95.04% | Tesseract |
| **Geschwindigkeit** | 2862ms | **898ms** | EasyOCR |
| **Speed-Up** | 1.0x | **3.2x** | EasyOCR |

### Key Findings:
- Tesseract: Hoechste Genauigkeit mit CLAHE-Preprocessing (81.25%)
- EasyOCR: 3.2x schneller, ideal fuer Echtzeit-Anwendungen
- Preprocessing: +25% Accuracy-Gewinn bei Tesseract
- Post-Correction: Behebt typische OCR-Fehler (1 I, O 0, 3 8, W H, Z 7)

## Projekt-Struktur

```
projekt/
├── data/
│   └── images/              # Input-Bilder (16 Kennzeichen)
│
├── scripts/
│   ├── config.py            # Zentrale Konfiguration
│   ├── run_all.py           # Vollstaendige Pipeline
│   ├── 01_yolo_crop.py      # YOLO Detektion
│   ├── 02_preprocess.py     # Preprocessing (S0-S6)
│   ├── 03_ocr_tesseract.py  # Tesseract OCR
│   ├── 04_ocr_easyocr.py    # EasyOCR (E0-E4)
│   └── 05_eval_and_figures.py # Evaluation
│
├── outputs/
│   ├── 01_yolo/
│   │   ├── crops_raw/       # Ausgeschnittene Kennzeichen
│   │   ├── annotated/       # Bilder mit Bounding Boxes
│   │   └── crops_manifest.csv
│   │
│   ├── 02_preproc/
│   │   ├── S0/ ... S6/      # Preprocessing-Varianten
│   │   └── preproc_manifest.csv
│   │
│   ├── 03_ocr_tesseract/
│   │   ├── tesseract_detail.csv
│   │   └── tesseract_summary.csv
│   │
│   ├── 04_ocr_easyocr/
│   │   ├── used_images/     # Verarbeitete Bilder pro Variante
│   │   ├── easyocr_detail.csv
│   │   └── easyocr_summary.csv
│   │
│   └── 05_eval/
│       ├── figures/         # Visualisierungen (32 Grid-Bilder)
│       ├── metrics_bestof.csv
│       ├── metrics_tesseract_by_scenario.csv
│       ├── metrics_easyocr_by_variant.csv
│       ├── best_tesseract_per_file.csv
│       └── best_easyocr_per_file.csv
│
└── weights/
    └── yolov8_plate.pt      # Trainiertes YOLO-Modell
```

## Quick Start

### Installation

```bash
# Virtuelle Umgebung erstellen (empfohlen)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Dependencies installieren
pip install -r requirements.txt

# Tesseract installieren (Windows)
# Download: https://github.com/UB-Mannheim/tesseract/wiki
```

### Pipeline ausfuehren

```bash
cd scripts
python run_all.py
```

**Laufzeit:** Ca. 3-5 Minuten fuer 16 Bilder

### Einzelne Stufen ausfuehren

```bash
# Nur YOLO Detektion
python 01_yolo_crop.py

# Nur Preprocessing
python 02_preprocess.py

# Nur Tesseract OCR
python 03_ocr_tesseract.py

# Nur EasyOCR
python 04_ocr_easyocr.py

# Nur Evaluation
python 05_eval_and_figures.py
```

## Pipeline-Details

### 1. YOLO Detektion
- **Modell**: YOLOv8 (Custom-trained auf Kennzeichen-Dataset)
- **Output**: Cropped Kennzeichen + Annotierte Bilder mit Bounding Boxes
- **Erfolgsrate**: 16/16 (100%)

### 2. Preprocessing (7 Szenarien)
- **S0**: Original (Baseline)
- **S1**: CLAHE (Kontrast-Verbesserung) - Beste fuer Tesseract
- **S2**: Bilateral Filter (Rauschentfernung)
- **S3**: Gamma 0.7 (Dunkler)
- **S4**: Gamma 1.4 (Heller)
- **S5**: Unsharp Mask (Schaerfung)
- **S6**: Adaptive Threshold (Binarisierung)

**Features:**
- Automatische EU-Band Erkennung & Entfernung
- Intelligente Rahmen-Erkennung
- Deskewing (Geradeausrichtung)

### 3. Tesseract OCR
- **3 PSM-Modi** (7, 8, 13) fuer optimale Erkennung
- **9 Binarisierungen** (Grayscale, Otsu, Otsu-Inv)
- **Post-Correction**: 1 I, O 0 Korrekturen
- **Best-of-Strategie**: Waehlt beste Erkennung nach Score

### 4. EasyOCR (5 Varianten)
- **E0**: Base (nur Padding & Resize) - Beste Variante
- **E1**: CLAHE
- **E2**: Bilateral + CLAHE
- **E3**: Gamma 0.7
- **E4**: Gamma 1.4

**Post-Correction (erweitert):**
- 1 I (verbessert mit Kontext)
- O 0 (kontextabhaengig)
- 3 8 (NEU)
- W H (NEU)
- Z 7 (NEU)

### 5. Evaluation & Visualisierung
- **32 Grid-Bilder**: Vergleich aller Varianten
- **6 Metrik-CSV-Dateien**: Umfassende Analysen
- **Best-of-Analysen**: Optimale Ergebnisse pro Bild

## Detaillierte Ergebnisse

### Tesseract Performance pro Szenario

| Szenario | Exakte Treffer | Accuracy | Aehnlichkeit | Laufzeit |
|----------|----------------|----------|--------------|----------|
| S0       | 9/16           | 56.25%   | 90.69%       | 2900ms   |
| **S1**   | **13/16**      | **81.25%** | **96.09%** | 2940ms   |
| S2       | 10/16          | 62.50%   | 89.53%       | 3021ms   |
| S3       | 9/16           | 56.25%   | 92.54%       | 3033ms   |

### EasyOCR Performance pro Variante

| Variante | Exakte Treffer | Accuracy | Aehnlichkeit | Laufzeit |
|----------|----------------|----------|--------------|----------|
| **E0**   | **12/16**      | **75.0%** | **94.14%** | **877ms** |
| E1       | 7/16           | 43.75%   | 85.45%       | 861ms    |
| E2       | 10/16          | 62.50%   | 90.58%       | 865ms    |
| E3       | 11/16          | 68.75%   | 93.36%       | 854ms    |

## Konfiguration

Alle Parameter in `scripts/config.py` anpassbar:

```python
# YOLO
YOLO_CONF = 0.25
BBOX_MARGIN_FRAC = 0.08

# Preprocessing
CUT_EU_BAND = True
SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5", "S6"]

# EasyOCR
EASY_VARIANTS = [
    ("E0_base", "S0"),
    ("E1_clahe", "S0"),
    # ...
]

# OCR
ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PLATE_REGEX = r"^[A-Z]{1,3}[A-Z]{1,2}\d{1,4}[EH]?$"
```

## Visualisierungen

Das Projekt generiert automatisch:

1. **YOLO Annotierte Bilder** (16 Stueck)
   - Originale mit gruenen Bounding Boxes
   - Pfad: `outputs/01_yolo/annotated/`

2. **Grid_S Bilder** (16 Stueck)
   - YOLO Crop + alle 7 Preprocessing-Szenarien
   - Pfad: `outputs/05_eval/figures/grid_S_*.png`

3. **Grid_E Bilder** (16 Stueck)
   - S0 + alle 5 EasyOCR-Varianten
   - Pfad: `outputs/05_eval/figures/grid_E_*.png`

## Fehleranalyse

### Typische OCR-Fehler (vor Post-Correction):
- PH12EFR → PHI2EFR (1 I)
- REGO227E → RE8G0227E (G 8, O 0)
- EWIMJ72 → EWIMJZ2 (7 Z)
- COECW560 → COECH560 (W H)

**Alle durch intelligente Post-Correction behoben!**

## Verwendung in der Bachelorarbeit

### Wichtige Dateien fuer den Bericht:

**Tabellen:**
1. `outputs/05_eval/metrics_bestof.csv` - Hauptvergleich
2. `outputs/05_eval/metrics_tesseract_by_scenario.csv`
3. `outputs/05_eval/metrics_easyocr_by_variant.csv`

**Abbildungen:**
1. `outputs/01_yolo/annotated/*.jpg` - YOLO Detektionen
2. `outputs/05_eval/figures/grid_S_*.png` - Preprocessing-Vergleich
3. `outputs/05_eval/figures/grid_E_*.png` - EasyOCR-Varianten

## Wichtige Erkenntnisse

1. **Preprocessing-Einfluss ist OCR-abhaengig:**
   - Tesseract profitiert stark von CLAHE (+25%)
   - EasyOCR funktioniert am besten mit minimaler Vorverarbeitung

2. **Trade-off zwischen Genauigkeit und Geschwindigkeit:**
   - Tesseract: Hoechste Genauigkeit, aber langsam
   - EasyOCR: Gute Balance, 3x schneller

3. **Post-Correction ist essenziell:**
   - Verbessert Erkennungsrate signifikant
   - Behebt typische Verwechslungen (1/I, O/0, etc.)

4. **EU-Band Entfernung funktioniert robust:**
   - 100% Erfolgsrate durch Kombination aus HSV und BGR

## Moegliche Erweiterungen

- Real-time Video-Stream Processing
- Multi-GPU Support fuer EasyOCR
- Ensemble-Methode (Tesseract + EasyOCR)
- Unterstuetzung fuer internationale Kennzeichen
- Web-Interface fuer Live-Demo
- Mobile App Integration

## Anforderungen

```
Python >= 3.13
opencv-python >= 4.8.0
ultralytics >= 8.0.0
pytesseract >= 0.3.10
easyocr >= 1.7.0
numpy >= 1.24.0
Pillow >= 10.0.0
```

**System:**
- Windows 10/11 (getestet)
- Tesseract 5.x installiert
- Ca. 2GB freier Speicher fuer Outputs

## Autor

**Bachelorarbeit - Informatik**
- Datum: Januar 2026
- Thema: Automatische Kennzeichenerkennung mit Deep Learning

## Danksagungen

- Ultralytics YOLO - YOLO Implementation
- Tesseract OCR - OCR Engine
- EasyOCR - Deep Learning OCR
- OpenCV Community
