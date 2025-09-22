import os
import csv
import glob
import math
import time
import argparse
from typing import Dict, List, Tuple

import cv2
import numpy as np


def load_ground_truth(data_dir: str) -> Dict[str, int]:
    gt_path = os.path.join(data_dir, "results.csv")
    gt = {}
    with open(gt_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row in reader:
            if not row:
                continue
            name, val = row[0].strip(), int(row[1])
            gt[name] = val
    return gt


def _normalize_name(name: str) -> str:
    # helper: lowercase stem without underscores/dashes/spaces
    stem = os.path.splitext(os.path.basename(name))[0].lower()
    return ''.join(ch for ch in stem if ch.isalnum())


def _build_image_index(data_dir: str) -> Dict[str, str]:
    # maps normalized name -> absolute path
    idx: Dict[str, str] = {}
    for fn in os.listdir(data_dir):
        if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp")):
            idx[_normalize_name(fn)] = os.path.join(data_dir, fn)
    return idx


# Zhang–Suen thinning (binary image in {0,1})
def thinning_zhang_suen(src: np.ndarray) -> np.ndarray:
    img = src.copy().astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in range(2):
            to_remove = []
            rows, cols = img.shape
            for i in range(1, rows - 1):
                # vectorized over columns for some speed
                for j in range(1, cols - 1):
                    p1 = img[i, j]
                    if p1 == 0:
                        continue
                    # neighbors (clockwise P2..P9)
                    p2 = img[i - 1, j]
                    p3 = img[i - 1, j + 1]
                    p4 = img[i, j + 1]
                    p5 = img[i + 1, j + 1]
                    p6 = img[i + 1, j]
                    p7 = img[i + 1, j - 1]
                    p8 = img[i, j - 1]
                    p9 = img[i - 1, j - 1]
                    neighbors = [p2, p3, p4, p5, p6, p7, p8, p9]
                    # A(p1): number of 0->1 transitions
                    A = 0
                    for k in range(8):
                        if neighbors[k] == 0 and neighbors[(k + 1) % 8] == 1:
                            A += 1
                    # B(p1): number of non-zero neighbors
                    B = sum(neighbors)
                    if A != 1 or B < 2 or B > 6:
                        continue
                    if step == 0:
                        if (p2 * p4 * p6) != 0:
                            continue
                        if (p4 * p6 * p8) != 0:
                            continue
                    else:
                        if (p2 * p4 * p8) != 0:
                            continue
                        if (p2 * p6 * p8) != 0:
                            continue
                    to_remove.append((i, j))
            if to_remove:
                changed = True
                for (i, j) in to_remove:
                    img[i, j] = 0
    return img


def count_x_in_mask(mask: np.ndarray) -> int:
    # Connected components on colored strokes (mask is uint8 0/255)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    H, W = mask.shape
    img_area = H * W

    count_x = 0
    for label in range(1, num_labels):
        x, y, w, h, area = stats[label]
        if area < 0.0005 * img_area or area > 0.15 * img_area:
            continue
        ar = w / max(h, 1)
        if ar < 0.35 or ar > 2.85:
            # X je približno kvadratnog odnosa
            continue

        comp = (labels == label).astype(np.uint8) * 255

        # Lagano zatvaranje da spojimo kratke prekide, pa tanjenje
        k = max(3, int(round(min(w, h) * 0.03)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, kernel, iterations=1)

        skel = thinning_zhang_suen((comp > 0).astype(np.uint8))

        if skel.sum() == 0:
            continue

        # Prebrojavanje suseda po 8-povezanosti
        K = np.array([[1,1,1],[1,10,1],[1,1,1]], dtype=np.uint8)  # 10 u centru da ga lako izbacimo
        neigh = cv2.filter2D(skel, -1, K, borderType=cv2.BORDER_CONSTANT)
        # vraćamo broj suseda: ukupno-10*pixel
        neigh = ((neigh - 10 * skel) > 0).astype(np.uint8) * 1  # binarizuj susedstvo
        # Ponovo izračunaj brojeve suseda (sada kao suma)
        neigh_count = cv2.filter2D(skel, -1, np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8), borderType=cv2.BORDER_CONSTANT)

        endpoints = np.logical_and(skel == 1, neigh_count == 1).sum()
        junctions = np.logical_and(skel == 1, neigh_count >= 3).sum()

        # Heuristike za X: bar jedna raskrsnica i najmanje 3 kraja grana
        if junctions >= 1 and endpoints >= 3:
            # Dodatno: skeleton dužina i gustina
            skel_len = skel.sum()
            density = skel_len / max(area, 1)
            if 0.01 < density < 0.25:
                count_x += 1

    return count_x


def _strokes_mask(img_bgr: np.ndarray, sat_thresh: int = 60, val_thresh: int = 60) -> np.ndarray:
    """Return binary mask of colored strokes (remove grid/white background)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]
    mask = ((S > sat_thresh) & (V > val_thresh)).astype(np.uint8) * 255
    h, w = mask.shape
    k = max(3, (min(h, w) // 100) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def _skeleton_features(skel: np.ndarray) -> tuple[int, int, float]:
    """Compute (endpoints, junctions, center_density) for a 0/1 skeleton image."""
    if skel.dtype != np.uint8:
        skel = skel.astype(np.uint8)
    # Neighbor count by 8-connectivity
    neigh_count = cv2.filter2D(skel, -1, np.array([[1,1,1],[1,0,1],[1,1,1]], dtype=np.uint8), borderType=cv2.BORDER_CONSTANT)
    endpoints = int(np.logical_and(skel == 1, neigh_count == 1).sum())
    junctions = int(np.logical_and(skel == 1, neigh_count >= 3).sum())
    # Center density
    h, w = skel.shape
    cy0, cy1 = int(h*0.35), int(h*0.65)
    cx0, cx1 = int(w*0.35), int(w*0.65)
    center = skel[cy0:cy1, cx0:cx1]
    center_density = float(center.sum()) / max(center.size, 1)
    return endpoints, junctions, center_density


def _has_hole(mask: np.ndarray) -> bool:
    """Return True if binary mask contains a hole (inner contour).
    Uses contour hierarchy (RETR_CCOMP).
    """
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return False
    hier = hier.squeeze(axis=0)
    # In CCOMP, each external contour may have children (holes) via the 'first_child' index at column 2
    # But OpenCV Python hierarchy format: [Next, Prev, FirstChild, Parent]
    for h in hier:
        first_child = int(h[2])
        parent = int(h[3])
        if parent != -1:
            # This contour has a parent -> it's a hole
            return True
        if first_child != -1:
            # Parent with a child hole
            return True
    return False


def _hole_area_fraction(mask: np.ndarray) -> float:
    """Return total inner (hole) area divided by component area using CCOMP hierarchy."""
    mask_u8 = (mask > 0).astype(np.uint8)
    total_area = int(cv2.countNonZero(mask_u8))
    if total_area == 0:
        return 0.0
    cnts, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0.0
    hier = hier.squeeze(axis=0)
    hole_area = 0
    for cnt, h in zip(cnts, hier):
        parent = int(h[3])
        if parent != -1:
            hole_area += int(abs(cv2.contourArea(cnt)))
    return float(hole_area) / float(total_area)


def _is_x_tile(tile_bgr: np.ndarray) -> bool:
    """Classify a single grid tile as X using topology and a hole test."""
    mask = _strokes_mask(tile_bgr)
    area = mask.size
    ink = cv2.countNonZero(mask)
    if ink < 0.01 * area:
        return False

    # Keep only the largest component
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num <= 1:
        return False
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    comp = np.where(labels == largest, 255, 0).astype(np.uint8)

    # Bridge gaps slightly
    h, w = comp.shape
    k = max(3, (min(h, w) // 60) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    comp = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, kernel, iterations=1)

    # Reject clear O by hole area
    if _hole_area_fraction(comp) > 0.03:
        return False

    # Skeletonize and compute features
    skel = thinning_zhang_suen((comp > 0).astype(np.uint8))
    if skel.sum() == 0:
        return False
    endpoints, junctions, center_density = _skeleton_features(skel)

    # X rules (previous stricter thresholds)
    if junctions >= 1 and 3 <= endpoints <= 8 and center_density > 0.02:
        return True
    if junctions >= 1 and endpoints == 2 and center_density > 0.04:
        return True
    return False


def count_x_by_grid(img_bgr: np.ndarray) -> int:
    """Count X by classifying each of the 3x3 tiles via skeleton topology.
    Reverted: simple equal-thirds tiles (no grid alignment).
    """
    h, w = img_bgr.shape[:2]
    xs = [0, w // 3, 2 * w // 3, w]
    ys = [0, h // 3, 2 * h // 3, h]

    count = 0
    for r in range(3):
        for c in range(3):
            x0, x1 = xs[c], xs[c + 1]
            y0, y1 = ys[r], ys[r + 1]
            tile = img_bgr[y0:y1, x0:x1]
            if _is_x_tile(tile):
                count += 1
    return count


def predict_count_x(img_bgr: np.ndarray) -> int:
    """Predict number of X symbols in an image using the reverted tile-wise method.
    Falls back to whole-image component analysis if needed.
    """
    fast = count_x_by_grid(img_bgr)
    if 0 <= fast <= 9:
        return fast

    # Fallback: whole-image strokes, then component-wise skeleton check
    H, W = img_bgr.shape[:2]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    Hc, Sc, Vc = cv2.split(hsv)
    sat_thresh = 60
    val_thresh = 60
    mask = np.where((Sc > sat_thresh) & (Vc > val_thresh), 255, 0).astype(np.uint8)
    k = max(3, int(round(min(H, W) * 0.008)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return count_x_in_mask(mask)


def _print_progress(i: int, total: int, width: int = 30, prefix: str = "Processing"):
    i = max(0, min(i, total))
    if total <= 0:
        bar = "".ljust(width)
        pct = 0
    else:
        ratio = i / total
        filled = int(ratio * width)
        bar = "█" * filled + "·" * (width - filled)
        pct = int(ratio * 100)
    print(f"\r{prefix} [{bar}] {i}/{total} ({pct}%)", end="", flush=True)


def evaluate_dataset(data_dir: str, max_images: int | None = None, show_progress: bool = True) -> Tuple[List[Tuple[str, int]], float]:
    gt = load_ground_truth(data_dir)
    # Build index of available images with normalized names
    idx = _build_image_index(data_dir)

    items = list(gt.items())
    if max_images is not None and max_images > 0:
        items = items[:max_images]

    preds: List[Tuple[str, int]] = []
    abs_errors = []

    total = len(items)
    start = time.time()

    for i, (fname, true_val) in enumerate(items, start=1):
        if show_progress:
            _print_progress(i - 1, total)

        resolved = idx.get(_normalize_name(fname))
        if not resolved:
            # Try alternative of switching extension png/jpg
            base = os.path.splitext(fname)[0]
            for ext in (".png", ".jpg", ".jpeg"):
                alt = idx.get(_normalize_name(base + ext))
                if alt:
                    resolved = alt
                    break
        if not resolved:
            print(f"\nUpozorenje: ne mogu da pronađem fajl za {fname}")
            continue

        img = cv2.imread(resolved, cv2.IMREAD_COLOR)
        if img is None:
            print(f"\nUpozorenje: ne mogu da učitam {resolved}")
            continue
        pred = predict_count_x(img)
        preds.append((os.path.basename(resolved), pred))
        abs_errors.append(abs(pred - true_val))

        if show_progress:
            _print_progress(i, total)

    if show_progress and total:
        elapsed = time.time() - start
        print(f"  done in {elapsed:.2f}s")

    mae = float(np.mean(abs_errors)) if abs_errors else float("nan")
    return preds, mae


def main():
    parser = argparse.ArgumentParser(description="Count X symbols in images")
    parser.add_argument("--data-dir", default=os.path.join(os.path.dirname(__file__), "data"), help="Path to dataset directory")
    parser.add_argument("--max-images", type=int, default=4, help="Limit number of images to process (use <=0 for all)")
    parser.add_argument("--no-progress", action="store_true", help="Disable progress bar")
    args = parser.parse_args()

    max_images = None if args.max_images is None or args.max_images <= 0 else args.max_images

    preds, mae = evaluate_dataset(args.data_dir, max_images=max_images, show_progress=not args.no_progress)

    # Sačuvaj predikcije
    with open("predictions.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "predicted_x"])
        writer.writerows(preds)

    print(f"Broj slika: {len(preds)}")
    print(f"MAE: {mae:.4f}")
    print("Predikcije su upisane u predictions.csv")


if __name__ == "__main__":
    main()