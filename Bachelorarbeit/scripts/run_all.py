# Fuehrt alle Pipeline-Schritte nacheinander aus

import subprocess
import sys

def run_script(script):
    """Fuehrt ein Python-Script aus."""
    print(f"\n{'='*60}")
    print(f"Starte: {script}")
    print('='*60)
    
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"FEHLER: {script} abgebrochen")
        sys.exit(result.returncode)

if __name__ == "__main__":
    scripts = [
        "01_yolo_crop.py",
        "02_preprocess.py",
        "03_ocr_tesseract.py",
        "04_ocr_easyocr.py",
        "05_eval_and_figures.py"
    ]
    
    print("Starte OCR Pipeline...")
    for script in scripts:
        run_script(script)
    
    print(f"\n{'='*60}")
    print("Pipeline erfolgreich abgeschlossen!")
    print('='*60)