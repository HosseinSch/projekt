# EasyOCR

import csv
import time
from pathlib import Path
import cv2
import easyocr
import numpy as np
import re
from config import OUT_PREP, OUT_EASY, LABELS_CSV, ALLOWLIST, PLATE_REGEX, EASY_VARIANTS


def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)


def normalize(text):
    """Uppercase und nur A-Z0-9."""
    text = (text or "").upper()
    return re.sub(r"[^A-Z0-9]", "", text)


def levenshtein(a, b):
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
    if not gt or not pred:
        return 0.0
    d = levenshtein(gt, pred)
    return max(0.0, 1.0 - d / max(len(gt), len(pred)))


def load_labels(csv_path):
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

    h, w = img.shape[:2]
    if w < 100:
        return False
    
    left_region = img[:, :int(w * 0.15)]
    hsv = cv2.cvtColor(left_region, cv2.COLOR_BGR2HSV)
    
    blue_mask = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))
    blue_ratio = np.sum(blue_mask > 0) / blue_mask.size
    
    return blue_ratio > 0.1


def cut_eu_band(img):
    cut_x = int(img.shape[1] * 0.085)
    return img[:, cut_x:]


def apply_easyocr_variant(img, variant_name):
    """Wendet Preprocessing-Variante an."""
    # Gemeinsame Vorbereitung
    WHITE = (255, 255, 255)
    MIN_HEIGHT = 120
    
    # Je nach Variante unterschiedliche Verarbeitung
    if variant_name == "E0_base":
        # E0: Nur Padding und Resize
        result = img.copy()
    
    elif variant_name == "E1_clahe":
        # E1: CLAHE Contrast Enhancement
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    elif variant_name == "E2_bilateral":
        # E2: Bilateral Filter + CLAHE
        bilateral = cv2.bilateralFilter(img, 9, 75, 75)
        gray = cv2.cvtColor(bilateral, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    
    elif variant_name == "E3_gamma07":
        # E3: Gamma-Korrektur 0.7 (dunkler, mehr Kontrast)
        gamma = 0.7
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 
                         for i in range(256)]).astype("uint8")
        result = cv2.LUT(img, table)
    
    elif variant_name == "E4_gamma14":
        # E4: Gamma-Korrektur 1.4 (heller, weniger Kontrast)
        gamma = 1.4
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 
                         for i in range(256)]).astype("uint8")
        result = cv2.LUT(img, table)
    
    else:
        # Fallback: Original
        result = img.copy()
    
    # Gemeinsame Nachbearbeitung: Padding
    result = cv2.copyMakeBorder(result, 6, 6, 6, 6, 
                                cv2.BORDER_CONSTANT, value=WHITE)
    
    # Gemeinsame Nachbearbeitung: Resize auf Mindesthoehe
    h, w = result.shape[:2]
    if h < MIN_HEIGHT:
        scale = MIN_HEIGHT / h
        new_w = int(w * scale)
        result = cv2.resize(result, (new_w, MIN_HEIGHT), 
                          interpolation=cv2.INTER_CUBIC)
    
    return result


def post_correct(pred):
    """Korrigiert typische EasyOCR-Fehler."""
    if not pred:
        return pred
    
    # Schritt 1: Intelligente Zeichenkorrektur mit Kontext-Analyse
    corrected = []
    for i, char in enumerate(pred):
        prev_char = corrected[i-1] if i > 0 else None
        next_char = pred[i+1] if i < len(pred) - 1 else None
        
        # 1 <-> I Korrektur (verbessert)
        if char == '1' and i <= 3:  # Erweitert auf Position 3
            # 1 -> I wenn umgeben von Buchstaben
            if prev_char and prev_char.isalpha():
                corrected.append('I')
            elif next_char and next_char.isalpha():
                corrected.append('I')
            else:
                corrected.append(char)
        
        elif char == 'I' and i > 2:
            # I -> 1 spaeter im Kennzeichen (Ziffern am Ende)
            if prev_char and prev_char.isdigit():
                corrected.append('1')
            elif next_char and next_char.isdigit():
                corrected.append('1')
            else:
                corrected.append(char)
        
        # O <-> 0 Korrektur (verbessert)
        elif char == 'O':
            # O -> 0 wenn umgeben von Ziffern oder nach Position 3
            if i >= 3 or (prev_char and prev_char.isdigit()) or (next_char and next_char.isdigit()):
                corrected.append('0')
            else:
                corrected.append(char)
        
        elif char == '0' and i <= 2:
            # 0 -> O am Anfang in Buchstaben-Kontext
            if (i == 0 or (prev_char and prev_char.isalpha())) and (next_char and next_char.isalpha()):
                corrected.append('O')
            else:
                corrected.append(char)
        
        # 3 <-> 8 Korrektur (NEU)
        elif char == '8' and i >= 2 and i <= 5:
            # 8 -> 3 in mittlerer Position nach Buchstaben
            # Typisch: REGO227E wird zu RE8GO227E erkannt
            if prev_char and prev_char.isalpha() and next_char and next_char.isalpha():
                corrected.append('3')
            else:
                corrected.append(char)
        
        # W <-> H Korrektur (NEU)
        elif char == 'H' and i >= 3 and i <= 6:
            # H -> W zwischen Buchstaben
            # Typisch: COECW560 wird zu COECH560
            if prev_char and prev_char.isalpha() and next_char and next_char.isdigit():
                corrected.append('W')
            else:
                corrected.append(char)
        
        # Z <-> 7 Korrektur (NEU)
        elif char == 'Z' and i >= 4:
            # Z -> 7 am Ende in Ziffern-Kontext
            # Typisch: EWIMJ72 wird zu EWIMJZ2
            if prev_char and (prev_char.isdigit() or prev_char.isalpha()):
                corrected.append('7')
            else:
                corrected.append(char)
        
        # N <-> M Korrektur (NEU) - nur wenn klar Fehler
        elif char == 'N' and i >= 2 and i <= 4:
            # Schwierig zu entscheiden, nur bei sehr klarem Kontext
            # Erstmal N beibehalten, koennte aber auch M sein
            corrected.append(char)
        
        else:
            corrected.append(char)
    
    result = ''.join(corrected)
    
    # Schritt 2: Entferne Extra-Zeichen am Ende
    # Deutsche Kennzeichen sind max 8 Zeichen
    if len(result) >= 9:
        # Wenn letztes Zeichen eine Ziffer ist, entfernen
        if result[-1].isdigit():
            result = result[:-1]
        # Oder wenn vorletztes ein Duplikat ist
        elif len(result) >= 2 and result[-1] == result[-2]:
            result = result[:-1]
    
    return result


def main():
    """Hauptfunktion: Fuehrt EasyOCR auf allen vorverarbeiteten Bildern aus."""
    
    print("Starte EasyOCR...")
    ensure_dir(OUT_EASY)
    
    # Ordner fuer verwendete Bilder erstellen
    used_images_dir = OUT_EASY / "used_images"
    ensure_dir(used_images_dir)
    for variant_name, _ in EASY_VARIANTS:
        ensure_dir(used_images_dir / variant_name)
    
    # Labels laden
    labels = load_labels(LABELS_CSV)
    print(f"  Geladen: {len(labels)} Ground-Truth-Labels")
    
    # EasyOCR Reader initialisieren
    print("  Initialisiere EasyOCR Reader (Englisch + Deutsch)...")
    reader = easyocr.Reader(["en", "de"], gpu=False, verbose=False)
    
    # Regex fuer valide Kennzeichen
    plate_regex = re.compile(PLATE_REGEX)
    
    # Statistiken pro Variante
    stats = {variant_name: {
        "n": 0,
        "valid": 0,
        "exact": 0,
        "sim": 0.0
    } for variant_name, _ in EASY_VARIANTS}
    
    # Input/Output Dateien
    input_manifest = OUT_PREP / "preproc_manifest.csv"
    output_detail = OUT_EASY / "easyocr_detail.csv"
    output_summary = OUT_EASY / "easyocr_summary.csv"
    
    if not input_manifest.exists():
        print(f"FEHLER: {input_manifest} nicht gefunden!")
        return
    
    print(f"  Verarbeite {len(EASY_VARIANTS)} EasyOCR-Varianten...")
    print(f"  Varianten: {', '.join(v[0] for v in EASY_VARIANTS)}")
    
    # Verarbeitung
    with input_manifest.open("r", encoding="utf-8") as fin, \
         output_detail.open("w", newline="", encoding="utf-8") as fout:
        
        reader_csv = csv.DictReader(fin, delimiter=";")
        writer = csv.writer(fout, delimiter=";")
        
        # Header schreiben
        writer.writerow([
            "id", "filename", "variant", "scenario", "gt", "pred",
            "exact", "similarity", "runtime_ms"
        ])
        
        processed_count = 0
        
        # Jedes Bild verarbeiten
        for row in reader_csv:
            preproc_path = row.get("preproc_path", "").strip()
            if not preproc_path:
                continue
            
            img_id = int(row["id"])
            filename = row["filename"]
            scenario = row["scenario"]
            ground_truth = labels.get(filename, "")
            
            # Pruefe jede EasyOCR-Variante
            for variant_name, variant_scenario in EASY_VARIANTS:
                # Nur das passende Szenario fuer diese Variante verarbeiten
                if scenario != variant_scenario:
                    continue
                
                # Bild laden
                img = cv2.imread(preproc_path)
                if img is None:
                    print(f"  Warnung: Konnte {preproc_path} nicht laden")
                    continue
                
                # EU-Band entfernen falls vorhanden
                if has_blue_band(img):
                    img = cut_eu_band(img)
                
                # Varianten-spezifisches Preprocessing anwenden
                img_processed = apply_easyocr_variant(img, variant_name)
                
                # Verarbeitetes Bild speichern fuer Figuren
                used_img_path = used_images_dir / variant_name / f"{img_id:04d}.png"
                cv2.imwrite(str(used_img_path), img_processed)
                
                # BGR zu RGB konvertieren (EasyOCR erwartet RGB)
                img_rgb = cv2.cvtColor(img_processed, cv2.COLOR_BGR2RGB)
                
                # OCR durchfuehren
                start_time = time.perf_counter()
                
                try:
                    # EasyOCR readtext ausfuehren
                    ocr_results = reader.readtext(
                        img_rgb,
                        detail=1,           # Gibt Bounding Boxes zurueck
                        paragraph=False,    # Keine Paragraph-Erkennung
                        allowlist=ALLOWLIST # Nur erlaubte Zeichen
                    )
                    
                    if ocr_results:
                        # Sortiere nach X-Position (links nach rechts)
                        ocr_results = sorted(ocr_results, 
                                           key=lambda x: min(p[0] for p in x[0]))
                        
                        # Kombiniere alle erkannten Texte
                        raw_text = "".join(result[1] for result in ocr_results)
                        prediction = normalize(raw_text)
                        prediction = post_correct(prediction)
                    else:
                        prediction = ""
                
                except Exception as e:
                    print(f"  Fehler bei EasyOCR von {filename} ({variant_name}): {e}")
                    prediction = ""
                
                runtime_ms = int((time.perf_counter() - start_time) * 1000)
                
                # Auswertung
                is_exact = (ground_truth == prediction) if ground_truth and prediction else False
                similarity = char_similarity(ground_truth, prediction) if ground_truth and prediction else 0.0
                
                # Statistiken aktualisieren
                stats[variant_name]["n"] += 1
                if prediction and plate_regex.match(prediction):
                    stats[variant_name]["valid"] += 1
                if is_exact:
                    stats[variant_name]["exact"] += 1
                stats[variant_name]["sim"] += similarity
                
                # Ergebnis schreiben
                writer.writerow([
                    img_id, filename, variant_name, scenario,
                    ground_truth, prediction, is_exact,
                    f"{similarity:.3f}", runtime_ms
                ])
                
                processed_count += 1
                
                # Fortschritt anzeigen
                if processed_count % 20 == 0:
                    print(f"    {processed_count} Bilder verarbeitet...")
    
    # Summary schreiben
    print("  Erstelle Zusammenfassung...")
    with output_summary.open("w", newline="", encoding="utf-8") as fsummary:
        writer = csv.writer(fsummary, delimiter=";")
        writer.writerow(["variant", "n", "valid", "exact", "accuracy", "similarity"])
        
        for variant_name, data in stats.items():
            n = data["n"]
            accuracy = f"{data['exact']/n:.3f}" if n > 0 else "0.000"
            avg_similarity = f"{data['sim']/n:.3f}" if n > 0 else "0.000"
            
            writer.writerow([
                variant_name, n, data["valid"], data["exact"],
                accuracy, avg_similarity
            ])
    
    print(f"\nFERTIG!")
    print(f"  Details: {output_detail}")
    print(f"  Summary: {output_summary}")


if __name__ == "__main__":
    main()
