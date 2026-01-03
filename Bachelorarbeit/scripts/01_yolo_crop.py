# YOLO Kennzeichen-Detektion
# Schneidet Kennzeichen aus Bildern aus

import csv
import time
from pathlib import Path
import cv2
from ultralytics import YOLO
from config import IMAGES_DIR, YOLO_WEIGHTS, OUT_YOLO, YOLO_CONF, BBOX_MARGIN_FRAC

def ensure_dir(p):
    """Erstellt Ordner falls nicht vorhanden."""
    p.mkdir(parents=True, exist_ok=True)

def expand_box(x1, y1, x2, y2, w, h, margin):
    """Vergroessert Bounding Box um margin (als Prozent der Box-Groesse)."""
    bw, bh = x2 - x1, y2 - y1
    mx, my = int(bw * margin), int(bh * margin)
    return (max(0, x1-mx), max(0, y1-my), min(w, x2+mx), min(h, y2+my))

def main():
    print("Starte YOLO Detektion...")
    ensure_dir(OUT_YOLO)
    crops_dir = OUT_YOLO / "crops_raw"
    annotated_dir = OUT_YOLO / "annotated"
    ensure_dir(crops_dir)
    ensure_dir(annotated_dir)
    
    # YOLO Modell laden
    model = YOLO(str(YOLO_WEIGHTS))
    images = sorted([p for p in IMAGES_DIR.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png"]])
    print(f"  {len(images)} Bilder gefunden")
    
    # CSV fuer Ergebnisse
    with (OUT_YOLO / "crops_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "filename", "conf", "crop_path", "annotated_path", "status"])
        
        detected = 0
        for idx, img_path in enumerate(images, 1):
            img = cv2.imread(str(img_path))
            if img is None:
                w.writerow([idx, img_path.name, "", "", "", "FAIL"])
                continue
            
            H, W = img.shape[:2]
            results = model(img, verbose=False)
            
            # Keine Detektion
            if not results or not results[0].boxes or len(results[0].boxes) == 0:
                w.writerow([idx, img_path.name, "", "", "", "NO_DET"])
                continue
            
            # Beste Detektion waehlen (hoechste Confidence)
            confs = results[0].boxes.conf.cpu().numpy()
            best = int(confs.argmax())
            conf = float(confs[best])
            
            # Zu niedrige Confidence
            if conf < YOLO_CONF:
                w.writerow([idx, img_path.name, f"{conf:.3f}", "", "", "LOW_CONF"])
                continue
            
            # Crop ausschneiden
            x1, y1, x2, y2 = results[0].boxes.xyxy[best].cpu().numpy().astype(int)
            x1_exp, y1_exp, x2_exp, y2_exp = expand_box(x1, y1, x2, y2, W, H, BBOX_MARGIN_FRAC)
            
            crop = img[y1_exp:y2_exp, x1_exp:x2_exp]
            crop_path = crops_dir / f"{idx:04d}_{img_path.stem}.png"
            cv2.imwrite(str(crop_path), crop)
            
            # Annotiertes Bild speichern (mit Bounding Box)
            annotated = img.copy()
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated, f"{conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            annotated_path = annotated_dir / f"{idx:04d}_{img_path.stem}_det.jpg"
            cv2.imwrite(str(annotated_path), annotated)
            
            w.writerow([idx, img_path.name, f"{conf:.3f}", str(crop_path), str(annotated_path), "OK"])
            detected += 1
    
    print(f"  {detected}/{len(images)} Kennzeichen erkannt")
    print(f"  Crops: {crops_dir}")
    print(f"  Annotierte Bilder: {annotated_dir}")
    print(f"  Output: {OUT_YOLO / 'crops_manifest.csv'}")
    print("Fertig!\n")

if __name__ == "__main__":
    main()
