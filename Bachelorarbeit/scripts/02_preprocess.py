# Preprocessing: EU-Band entfernen, Rahmen schneiden, verschiedene Szenarien

import csv
from pathlib import Path
import cv2
import numpy as np
from config import OUT_YOLO, OUT_PREP, SCENARIOS, CUT_EU_BAND, EU_BAND_CUT_FRAC, EU_BAND_MIN_WIDTH

def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)

def detect_eu_band_edge(img_bgr):
    """Findet rechten Rand des blauen EU-Streifens."""
    if img_bgr is None:
        return None

    h, w = img_bgr.shape[:2]
    if w < 60 or h < 30:
        return None

    # ROI: mittlere Hoehe, linker Streifen
    y0 = int(h * 0.18)
    y1 = int(h * 0.85)
    x1 = min(int(w * 0.28), 160)

    y0 = max(0, min(y0, h - 1))
    y1 = max(y0 + 1, min(y1, h))
    x1 = max(1, min(x1, w))

    roi = img_bgr[y0:y1, :x1]
    roi_h, roi_w = roi.shape[:2]
    if roi_w < 10 or roi_h < 10:
        return None

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Blau-Maske
    lower_blue = np.array([90, 80, 60])
    upper_blue = np.array([150, 255, 255])
    mask_hsv = cv2.inRange(hsv, lower_blue, upper_blue)

    # BGR-Dominanz
    b, g, r = cv2.split(roi)
    b16 = b.astype(np.int16)
    g16 = g.astype(np.int16)
    r16 = r.astype(np.int16)
    mask_bgr = ((b16 > g16 + 25) & (b16 > r16 + 25) & (b >= 60)).astype(np.uint8) * 255

    mask = cv2.bitwise_or(mask_hsv, mask_bgr)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best = None
    min_area = roi_h * roi_w * 0.01

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue

        x, y, ww, hh = cv2.boundingRect(c)

        # EU-Streifen ist links, hoch, schmal
        if x > roi_w * 0.12:
            continue
        if hh < roi_h * 0.55:
            continue
        if ww > roi_w * 0.40:
            continue

        score = area - (x * 50)
        if best is None or score > best[0]:
            best = (score, x, ww)

    if best is not None:
        _, x, ww = best
        cut = int(x + ww + 2)
        return max(0, min(cut, w - 1))

    # Fallback: Spalten-Scan
    cut = _find_blue_band_edge(mask, roi_h, roi_w)
    if cut is None:
        return None
    return max(0, min(int(cut), w - 1))

def _find_blue_band_edge(mask, h, w):
    """Finde erste blaue Region von links."""
    in_blue_region = False
    blue_region_end = 0
    first_blue_x = 0

    for x in range(w):
        col = mask[:, x]
        blue_count = np.sum(col > 0)
        threshold = h * 0.15

        if blue_count >= threshold:
            if not in_blue_region:
                first_blue_x = x
            in_blue_region = True
            blue_region_end = x
        elif in_blue_region:
            break

    if not in_blue_region:
        return None

    max_start = max(12, int(w * 0.06))
    max_end = int(w * 0.25)
    min_width = max(6, int(w * 0.03))

    band_width = blue_region_end - first_blue_x + 1
    if first_blue_x <= max_start and blue_region_end < max_end and band_width >= min_width:
        return blue_region_end + 1

    return None


def detect_and_remove_bottom_border(img_bgr):
    """Entfernt dunklen Rand unten."""
    h, w = img_bgr.shape[:2]
    if h < 20:
        return img_bgr, 0
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # Mitte
    mid_start, mid_end = int(h * 0.40), int(h * 0.60)
    mid_mean = np.mean(gray[mid_start:mid_end, :])
    
    # Unten
    bottom_start = int(h * 0.80)
    bot_mean = np.mean(gray[bottom_start:, :])
    
    if mid_mean - bot_mean < 10:
        return img_bgr, 0
    
    threshold = (mid_mean + bot_mean) / 2
    
    # Finde dunkle Zeilen
    first_dark = None
    last_dark = h - 1
    
    for y in range(bottom_start, h):
        if np.mean(gray[y, :]) < threshold:
            if first_dark is None:
                first_dark = y
            last_dark = y
    
    if first_dark is None:
        return img_bgr, 0
    
    cut = h - first_dark
    
    # Max 20%, Min 2
    cut = min(cut, int(h * 0.20))
    if cut < 2:
        return img_bgr, 0
    
    return img_bgr[:h-cut, :], cut

def cut_eu_band_if_enabled(img_bgr):
    """Schneidet EU-Band links ab."""
    if not CUT_EU_BAND:
        return img_bgr, "OFF"

    h, w = img_bgr.shape[:2]
    if w <= 0 or h <= 0:
        return img_bgr, "EMPTY"

    # Blautest
    def _left_blue_pct(img):
        hh, ww = img.shape[:2]
        lw = min(int(ww * 0.2), 80)
        if lw <= 0:
            return 0.0

        y0 = int(hh * 0.15)
        y1 = int(hh * 0.85)

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        H, S, V = cv2.split(hsv)
        H = H[y0:y1, :lw]
        S = S[y0:y1, :lw]
        V = V[y0:y1, :lw]

        mask = (H >= 95) & (H <= 150) & (S >= 120) & (V >= 120)
        blue = float(mask.sum())
        total = float(mask.size) if mask.size else 1.0
        return 100.0 * blue / total

    left_blue = _left_blue_pct(img_bgr)

    # EU-Band erkennen
    cut = None
    if w >= 60:
        cut = detect_eu_band_edge(img_bgr)

    if cut is None:
        if left_blue < 3.0:
            return img_bgr, "NO_BAND"

        if w < EU_BAND_MIN_WIDTH and left_blue < 12.0:
            return img_bgr, "SKIP_SMALL"

        cut = int(w * EU_BAND_CUT_FRAC)
        status = "STATIC_SMALL" if w < EU_BAND_MIN_WIDTH else "STATIC"
    else:
        status = "AUTO_SMALL" if w < EU_BAND_MIN_WIDTH else "AUTO"

    cut = max(0, min(int(cut), w - 1))

    # Nachpruefung: falls noch blau uebrig
    cropped = img_bgr[:, cut:]
    blue_pct = _left_blue_pct(cropped)
    max_allowed_pct = 1.0
    max_cut_frac = 0.30
    step_px = max(3, int(w * 0.03))
    extended = False

    while blue_pct > max_allowed_pct and cut < int(w * max_cut_frac):
        cut += step_px
        cut = min(cut, int(w * max_cut_frac))
        cropped = img_bgr[:, cut:]
        blue_pct = _left_blue_pct(cropped)
        extended = True

    if extended:
        status = status + "_EXT"

    cut = max(0, min(int(cut), w - 1))
    return img_bgr[:, cut:], f"{status}_{cut}px"

def adjust_gamma(img_bgr, gamma):
    """Gamma-Korrektur."""
    x = img_bgr.astype(np.float32) / 255.0
    y = np.power(x, gamma)
    return np.clip(y * 255.0, 0, 255).astype(np.uint8)

def deskew_image(img_bgr):
    """Geraderuecken bei schiefem Bild."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=30, maxLineGap=10)
    
    if lines is None:
        return img_bgr
    
    angles = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.arctan2(y2 - y1, x2 - x1) * 180.0 / np.pi
        if -45 < angle < 45:
            angles.append(angle)
    
    if not angles:
        return img_bgr
    
    median_angle = np.median(angles)
    
    if abs(median_angle) < 0.5:
        return img_bgr
    
    h, w = img_bgr.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    rotated = cv2.warpAffine(img_bgr, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return rotated

def to_bgr(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img

def scenario_apply(img_bgr, scenario):
    """Wendet Preprocessing-Szenario an."""
    if scenario == "S0":
        return img_bgr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    if scenario == "S1":  # CLAHE
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        return to_bgr(enhanced)

    if scenario == "S2":  # bilateral denoise
        den = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
        return to_bgr(den)

    if scenario == "S3":  # gamma 0.7
        return adjust_gamma(img_bgr, 0.7)

    if scenario == "S4":  # gamma 1.4
        return adjust_gamma(img_bgr, 1.4)

    if scenario == "S5":  # unsharp mask
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        sharp = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)
        return to_bgr(sharp)

    if scenario == "S6":  # adaptive threshold
        if np.mean(gray) < 80:
            gray = cv2.equalizeHist(gray)
        
        thr = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            15, 5
        )
        return to_bgr(thr)

    return img_bgr

def main():
    print("Starte Preprocessing...")
    ensure_dir(OUT_PREP)

    in_manifest = OUT_YOLO / "crops_manifest.csv"
    out_manifest = OUT_PREP / "preproc_manifest.csv"

    # Szenario-Ordner
    for s in SCENARIOS:
        ensure_dir(OUT_PREP / s)

    count = 0
    with in_manifest.open("r", encoding="utf-8") as fin, out_manifest.open("w", newline="", encoding="utf-8") as fout:
        r = csv.DictReader(fin, delimiter=";")
        w = csv.writer(fout, delimiter=";")
        w.writerow(["id", "filename", "scenario", "raw_crop_path", "preproc_path", "eu_cut"])

        for row in r:
            if (row.get("status") or "") != "OK":
                continue

            crop_path = (row.get("crop_path") or "").strip()
            if not crop_path:
                continue

            img = cv2.imread(crop_path)
            if img is None:
                continue

            # Unteren Border entfernen
            img, bottom_cut = detect_and_remove_bottom_border(img)
            
            # EU-Band schneiden
            img_cut, cut_mode = cut_eu_band_if_enabled(img)
            img_cut = deskew_image(img_cut)
            
            cut_mode = f"{cut_mode}_B{bottom_cut}px"

            crop_id = int(row["id"])
            fn = row["filename"]

            for s in SCENARIOS:
                proc = scenario_apply(img_cut, s)
                out_path = OUT_PREP / s / f"{crop_id:04d}_{Path(crop_path).stem}_{s}.png"
                cv2.imwrite(str(out_path), proc)
                w.writerow([crop_id, fn, s, crop_path, str(out_path), cut_mode])
            
            count += 1

    print(f"  {count} Crops verarbeitet")
    print(f"  {len(SCENARIOS)} Szenarien: {', '.join(SCENARIOS)}")
    print(f"  Output: {out_manifest}")
    print("Fertig!")

if __name__ == "__main__":
    main()

