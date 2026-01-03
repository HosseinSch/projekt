# Evaluation und Figuren
import csv
from pathlib import Path

import cv2
import numpy as np

from config import OUT_YOLO, OUT_PREP, OUT_TESS, OUT_EASY, OUT_EVAL, SCENARIOS, EASY_VARIANTS

def ensure_dir(p):
    p.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter=";"))


def to_bool(v) -> bool:
    s = str(v).strip().lower()
    return s in ("true", "1", "yes", "y")


def image_with_label(img, label: str):
    out = img.copy()
    cv2.putText(out, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    return out


def resize_to_h(img, h=160):
    ih, iw = img.shape[:2]
    if ih == h:
        return img
    scale = h / max(ih, 1)
    return cv2.resize(img, (max(1, int(iw * scale)), h), interpolation=cv2.INTER_AREA)


def hstack(imgs, gap=10):
    if not imgs:
        return None
    h = max(im.shape[0] for im in imgs)
    gap_img = np.full((h, gap, 3), 255, dtype=np.uint8)
    out = None
    for im in imgs:
        im2 = resize_to_h(im, h)
        out = im2 if out is None else np.hstack([out, gap_img, im2])
    return out


def write_metrics(rows, group_key, out_csv: Path):
    """
    rows: list[dict] aus detail csv
    group_key: 'scenario' oder 'variant'
    """
    groups = {}
    for r in rows:
        g = (r.get(group_key) or "").strip()
        if not g:
            continue
        groups.setdefault(g, []).append(r)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([
            group_key, "n", "pred_nonempty", "regex_valid", "regex_rate_pred",
            "exact_match", "plate_accuracy", "char_similarity_mean", "runtime_mean_ms"
        ])

        for g in sorted(groups.keys()):
            sub = groups[g]
            n = len(sub)

            pn = 0
            rv = 0
            ex = 0
            sim_sum = 0.0
            sim_n = 0
            rt_sum = 0.0

            for r in sub:
                pred = (r.get("pred_norm") or r.get("pred") or "").strip()
                ok = to_bool(r.get("regex_ok"))
                exact = to_bool(r.get("exact_match") or r.get("exact"))

                pn += 1 if pred else 0
                rv += 1 if ok else 0
                ex += 1 if exact else 0

                try:
                    sim = float(r.get("char_similarity") or r.get("similarity") or 0.0)
                except:
                    sim = 0.0
                sim_sum += sim
                sim_n += 1

                try:
                    rt = float(r.get("runtime_ms") or 0.0)
                except:
                    rt = 0.0
                rt_sum += rt

            rr = (rv / pn) if pn else 0.0
            acc = (ex / n) if n else 0.0
            csm = (sim_sum / sim_n) if sim_n else 0.0
            rtm = (rt_sum / n) if n else 0.0

            w.writerow([g, n, pn, rv, f"{rr:.4f}", ex, f"{acc:.4f}", f"{csm:.4f}", f"{rtm:.1f}"])


def best_per_file(rows, group_key):
    """
    Best-of pro filename nach: exact > similarity > regex_ok > length
    """
    best = {}

    for r in rows:
        fn = (r.get("filename") or "").strip()
        if not fn:
            continue

        pred = (r.get("pred_norm") or r.get("pred") or "").strip()
        ok = to_bool(r.get("regex_ok"))
        exact = to_bool(r.get("exact_match") or r.get("exact"))

        try:
            sim = float(r.get("char_similarity") or r.get("similarity") or 0.0)
        except:
            sim = 0.0

        score = 0.0
        if exact:
            score += 1000.0
        score += sim * 100.0
        if ok:
            score += 10.0
        score += min(len(pred), 10)

        if fn not in best or score > best[fn]["score"]:
            # Store normalized values directly
            normalized_row = dict(r)
            normalized_row["pred_norm"] = pred
            normalized_row["exact_match"] = exact
            normalized_row["char_similarity"] = sim
            best[fn] = {"score": score, "row": normalized_row}

    out = []
    for fn in sorted(best.keys()):
        out.append(best[fn]["row"])
    return out


def find_preproc_image(sid: int, scenario: str):
    scen_dir = OUT_PREP / scenario
    if not scen_dir.exists():
        return None
    matches = sorted(scen_dir.glob(f"{sid:04d}_*_{scenario}.png"))
    if not matches:
        return None
    return str(matches[0])


def main():
    ensure_dir(OUT_EVAL)
    fig_dir = OUT_EVAL / "figures"
    ensure_dir(fig_dir)

    # --- Load detail CSVs
    tess_detail = read_csv(OUT_TESS / "tesseract_detail.csv")
    easy_detail = read_csv(OUT_EASY / "easyocr_detail.csv")

    # Normalize field names so downstream logic always has pred_norm/exact_match/char_similarity
    def normalize_rows(rows):
        out = []
        for r in rows:
            base = { (k.strip() if isinstance(k, str) else k): v for k, v in r.items() }
            r = dict(base)
            r["pred_norm"] = (r.get("pred_norm") or r.get("pred") or "").strip()
            r["exact_match"] = r.get("exact_match") if "exact_match" in r else r.get("exact")
            r["char_similarity"] = r.get("char_similarity") if "char_similarity" in r else r.get("similarity")
            out.append(r)
        return out

    tess_detail = normalize_rows(tess_detail)
    easy_detail = normalize_rows(easy_detail)

    # --- Metrics by scenario/variant
    out_tess_metrics = OUT_EVAL / "metrics_tesseract_by_scenario.csv"
    out_easy_metrics = OUT_EVAL / "metrics_easyocr_by_variant.csv"
    write_metrics(tess_detail, "scenario", out_tess_metrics)
    write_metrics(easy_detail, "variant", out_easy_metrics)

    # --- Best-of per file CSVs
    best_t = best_per_file(tess_detail, "scenario")
    best_e = best_per_file(easy_detail, "variant")

    out_best_t = OUT_EVAL / "best_tesseract_per_file.csv"
    out_best_e = OUT_EVAL / "best_easyocr_per_file.csv"

    with out_best_t.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["filename", "scenario", "pred_norm", "gt", "exact_match", "char_similarity", "runtime_ms"])
        for r in best_t:
            w.writerow([
                r.get("filename", ""),
                r.get("scenario", ""),
                r.get("pred_norm", ""),
                r.get("gt", ""),
                r.get("exact_match", ""),
                r.get("char_similarity", ""),
                r.get("runtime_ms", ""),
            ])

    with out_best_e.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["filename", "variant", "pred_norm", "gt", "exact_match", "char_similarity", "runtime_ms", "ocr_conf"])
        for r in best_e:
            w.writerow([
                r.get("filename", ""),
                r.get("variant", ""),
                r.get("pred_norm", ""),
                r.get("gt", ""),
                r.get("exact_match", ""),
                r.get("char_similarity", ""),
                r.get("runtime_ms", ""),
                r.get("ocr_conf", ""),
            ])

    # --- Best-of metrics (2 rows: Tesseract vs EasyOCR)
    out_best_metrics = OUT_EVAL / "metrics_bestof.csv"
    with out_best_metrics.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["model", "n_files", "exact_match", "plate_accuracy", "char_similarity_mean", "runtime_mean_ms"])

        def agg_best(rows):
            n = len(rows)
            ex = 0
            sim_sum = 0.0
            rt_sum = 0.0
            for r in rows:
                ex += 1 if to_bool(r.get("exact_match")) else 0
                try:
                    sim_sum += float(r.get("char_similarity") or 0.0)
                except:
                    pass
                try:
                    rt_sum += float(r.get("runtime_ms") or 0.0)
                except:
                    pass
            acc = (ex / n) if n else 0.0
            sim_m = (sim_sum / n) if n else 0.0
            rt_m = (rt_sum / n) if n else 0.0
            return n, ex, acc, sim_m, rt_m

        n, ex, acc, sim_m, rt_m = agg_best(best_t)
        w.writerow(["Tesseract_bestof", n, ex, f"{acc:.4f}", f"{sim_m:.4f}", f"{rt_m:.1f}"])

        n, ex, acc, sim_m, rt_m = agg_best(best_e)
        w.writerow(["EasyOCR_bestof", n, ex, f"{acc:.4f}", f"{sim_m:.4f}", f"{rt_m:.1f}"])

    # --- Figures S: YOLO crop + S0..S6
    yolo_manifest = read_csv(OUT_YOLO / "crops_manifest.csv")
    for row in yolo_manifest:
        if (row.get("status") or "") != "OK":
            continue

        sid = int(row["id"])
        crop_path = (row.get("crop_path") or "").strip()
        if not crop_path:
            continue

        crop = cv2.imread(crop_path)
        if crop is None:
            continue

        imgs = [image_with_label(crop, "YOLO")]

        for s in SCENARIOS:
            p = find_preproc_image(sid, s)
            if not p:
                continue
            im = cv2.imread(p)
            if im is None:
                continue
            imgs.append(image_with_label(im, s))

        grid = hstack(imgs, gap=10)
        if grid is not None:
            out_img = fig_dir / f"grid_S_{sid:04d}_{Path(crop_path).stem}.png"
            cv2.imwrite(str(out_img), grid)

    # --- Figures E: S0 + E0..E4 (aus OUT_EASY/used_images)
    # Voraussetzung: 04_ocr_easyocr.py hat used_images/<variant>/<sid>.png gespeichert.
    for row in yolo_manifest:
        if (row.get("status") or "") != "OK":
            continue

        sid = int(row["id"])
        crop_path = (row.get("crop_path") or "").strip()
        if not crop_path:
            continue

        imgs = []

        # S0 als Referenz (Preproc)
        p_s0 = find_preproc_image(sid, "S0")
        if p_s0:
            s0 = cv2.imread(p_s0)
            if s0 is not None:
                imgs.append(image_with_label(s0, "S0"))

        # E-Varianten (das sind die Bilder, die EasyOCR wirklich gesehen hat)
        for variant_name, _ in EASY_VARIANTS:
            p = OUT_EASY / "used_images" / variant_name / f"{sid:04d}.png"
            if not p.exists():
                continue
            im = cv2.imread(str(p))
            if im is None:
                continue
            imgs.append(image_with_label(im, variant_name))

        grid = hstack(imgs, gap=10)
        if grid is not None and len(imgs) > 1:
            out_img = fig_dir / f"grid_E_{sid:04d}_{Path(crop_path).stem}.png"
            cv2.imwrite(str(out_img), grid)

    print("OK:", out_tess_metrics)
    print("OK:", out_easy_metrics)
    print("OK:", out_best_metrics)
    print("OK:", out_best_t)
    print("OK:", out_best_e)
    print("OK figures:", fig_dir)


if __name__ == "__main__":
    main()
