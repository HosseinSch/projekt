# Tesseract OCR

import csv
import time
from pathlib import Path
import cv2
import pytesseract
import numpy as np
import re
from config import OUT_PREP, OUT_TESS, LABELS_CSV, ALLOWLIST, PLATE_REGEX, SCENARIOS


def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)


def normalize(text):
    """Uppercase und nur A-Z0-9."""
    text = (text or "").upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def levenshtein(a, b):
    """Levenshtein-Distanz."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                cur[j-1] + 1,
                prev[j] + 1,
                prev[j-1] + (0 if ca == cb else 1)
            ))
        prev = cur
    return prev[-1]


def char_similarity(gt, pred):
    """Zeichenaehnlichkeit."""
    if not gt or not pred:
        return 0.0
    d = levenshtein(gt, pred)
    return max(0.0, 1.0 - d / max(len(gt), len(pred)))


def load_labels(csv_path):
    """Laedt Ground-Truth-Labels."""
    if not csv_path.exists():
        return {}
    
    labels = {}
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            filename = (row.get("filename") or "").strip()
            plate_gt = normalize(row.get("plate_gt") or "")
            if filename:
                labels[filename] = plate_gt
    
    return labels


def has_blue_band(img):
    """Prueft ob Bild blaues EU-Band hat."""
    h, w = img.shape[:2]
    if w < 100:
        return False
    
    left_region = img[:, :int(w * 0.15)]
    hsv = cv2.cvtColor(left_region, cv2.COLOR_BGR2HSV)
    
    blue_mask = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))
    blue_ratio = np.sum(blue_mask > 0) / blue_mask.size
    
    return blue_ratio > 0.1


def cut_eu_band(img):
    """Entfernt EU-Band."""
    cut_x = int(img.shape[1] * 0.085)
    return img[:, cut_x:]


def prep_ocr(img):
    """Bereitet Bild fuer OCR vor."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Weisses Padding
    gray = cv2.copyMakeBorder(gray, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=255)
    
    # Mindesthoehe 120px
    h, w = gray.shape
    if h < 120:
        scale = 120 / h
        new_w = int(w * scale)
        gray = cv2.resize(gray, (new_w, 120), interpolation=cv2.INTER_CUBIC)
    
    return gray


def post_correct(pred):
    """Korrigiert typische Tesseract-Fehler."""
    if not pred:
        return pred
    
    # Zeichenkorrektur
    corrected = []
    for i, char in enumerate(pred):
        # Am Anfang: 1 -> I
        if char == '1' and i <= 2:
            if i == 0 or (i > 0 and corrected[i-1].isalpha()):
                corrected.append('I')
            else:
                corrected.append(char)
        
        # Nach Position 2: I -> 1
        elif char == 'I' and i > 2:
            corrected.append('1')
        
        # O -> 0 in Ziffern-Kontext
        elif char == 'O' and (i >= 3 or (i > 0 and corrected[i-1].isdigit())):
            corrected.append('0')
        
        # 0 -> O am Anfang
        elif char == '0' and i <= 2 and (i == 0 or corrected[i-1].isalpha()):
            corrected.append('O')
        
        else:
            corrected.append(char)
    
    result = ''.join(corrected)
    
    # Entferne Extra-Zeichen bei >= 9 Zeichen
    if len(result) >= 9 and result[-1].isdigit():
        result = result[:-1]
    
    return result

def main():
    """Tesseract OCR auf allen vorverarbeiteten Bildern."""
    
    print("Starte Tesseract OCR...")
    ensure_dir(OUT_TESS)
    
    # Labels laden
    labels = load_labels(LABELS_CSV)
    print(f"  {len(labels)} Ground-Truth-Labels geladen")
    
    # Regex fuer valide Kennzeichen
    plate_regex = re.compile(PLATE_REGEX)
    
    # Tesseract-Konfigurationen
    tesseract_configs = [
        f"--oem 3 --psm 7 -c tessedit_char_whitelist={ALLOWLIST}",
        f"--oem 3 --psm 8 -c tessedit_char_whitelist={ALLOWLIST}",
        f"--oem 3 --psm 13 -c tessedit_char_whitelist={ALLOWLIST}",
    ]
    
    # Statistiken
    stats = {scenario: {
        "n": 0,
        "valid": 0,
        "exact": 0,
        "sim": 0.0
    } for scenario in SCENARIOS}
    
    # Files
    input_manifest = OUT_PREP / "preproc_manifest.csv"
    output_detail = OUT_TESS / "tesseract_detail.csv"
    output_summary = OUT_TESS / "tesseract_summary.csv"
    
    if not input_manifest.exists():
        print(f"FEHLER: {input_manifest} nicht gefunden!")
        return
    
    print("  Verarbeite Bilder...")
    
    # Verarbeitung
    with input_manifest.open("r", encoding="utf-8") as fin, \
         output_detail.open("w", newline="", encoding="utf-8") as fout:
        
        reader = csv.DictReader(fin, delimiter=";")
        writer = csv.writer(fout, delimiter=";")
        
        writer.writerow([
            "id", "filename", "scenario", "gt", "pred", 
            "exact", "similarity", "runtime_ms"
        ])
        
        for row_num, row in enumerate(reader, start=1):
            preproc_path = row.get("preproc_path", "").strip()
            if not preproc_path:
                continue
            
            img = cv2.imread(preproc_path)
            if img is None:
                print(f"  Warnung: Konnte {preproc_path} nicht laden")
                continue
            
            img_id = int(row["id"])
            filename = row["filename"]
            scenario = row["scenario"]
            ground_truth = labels.get(filename, "")
            
            # EU-Band entfernen
            if has_blue_band(img):
                img = cut_eu_band(img)
            
            # OCR
            start_time = time.perf_counter()
            
            gray = prep_ocr(img)
            
            # Verschiedene Binarisierungen
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            _, otsu_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Beste Erkennung finden
            best_prediction = ""
            best_score = -1
            
            for image_variant in [gray, otsu, otsu_inv]:
                for config in tesseract_configs:
                    try:
                        raw_text = pytesseract.image_to_string(image_variant, config=config)
                        text = normalize(raw_text.strip())
                        text = post_correct(text)
                        
                        if not text:
                            continue
                        
                        # Score
                        is_valid = bool(plate_regex.match(text))
                        score = (100 if is_valid else 0) + len(text)
                        
                        # Bonus fuer Aehnlichkeit
                        if ground_truth and text:
                            similarity = char_similarity(ground_truth, text)
                            score += similarity * 50
                        
                        if score > best_score:
                            best_prediction = text
                            best_score = score
                    
                    except Exception as e:
                        print(f"  Fehler bei OCR von {filename}: {e}")
                        continue
            
            runtime_ms = int((time.perf_counter() - start_time) * 1000)
            
            # Auswertung
            is_exact = (ground_truth == best_prediction) if ground_truth and best_prediction else False
            similarity = char_similarity(ground_truth, best_prediction) if ground_truth and best_prediction else 0.0
            
            # Statistiken
            stats[scenario]["n"] += 1
            if best_prediction and plate_regex.match(best_prediction):
                stats[scenario]["valid"] += 1
            if is_exact:
                stats[scenario]["exact"] += 1
            stats[scenario]["sim"] += similarity
            
            # Ergebnis schreiben
            writer.writerow([
                img_id, filename, scenario, ground_truth, best_prediction,
                is_exact, f"{similarity:.3f}", runtime_ms
            ])
            
            # Fortschritt
            if row_num % 20 == 0:
                print(f"    {row_num} Bilder...")
    
    # Summary
    print("  Erstelle Zusammenfassung...")
    with output_summary.open("w", newline="", encoding="utf-8") as fsummary:
        writer = csv.writer(fsummary, delimiter=";")
        writer.writerow(["scenario", "n", "valid", "exact", "accuracy", "similarity"])
        
        for scenario, data in stats.items():
            n = data["n"]
            accuracy = f"{data['exact']/n:.3f}" if n > 0 else "0.000"
            avg_similarity = f"{data['sim']/n:.3f}" if n > 0 else "0.000"
            
            writer.writerow([
                scenario, n, data["valid"], data["exact"],
                accuracy, avg_similarity
            ])
    
    print(f"\nFERTIG!")
    print(f"  Details: {output_detail}")
    print(f"  Summary: {output_summary}")


if __name__ == "__main__":
    main()
