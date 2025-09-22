import os
import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import convolve

DATA_DIR = "data"  # images: game1.png..game10.png, and results.csv

# ---------------- segmentation (remove black grid, keep colored strokes) ----------------
def colored_strokes_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    b, g, r = cv2.split(bgr)

    # Adaptive on saturation + permissive RGB colorfulness (handles pale colors)
    s_blur = cv2.GaussianBlur(s, (5, 5), 0)
    otsu_thr, _ = cv2.threshold(s_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_sat = (s > int(otsu_thr)).astype(np.uint8)

    maxc = np.maximum(np.maximum(r, g), b).astype(np.int16)
    minc = np.minimum(np.minimum(r, g), b).astype(np.int16)
    delta = (maxc - minc).astype(np.uint8)
    mask_delta = (delta > 12).astype(np.uint8)

    # Remove black grid via value
    mask = ((v > 40) & ((mask_sat == 1) | (mask_delta == 1))).astype(np.uint8) * 255

    H, W = mask.shape
    k = max(3, int(round(min(H, W) * 0.008)))
    k = k + 1 if k % 2 == 0 else k
    ell_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    ell_big   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))

    # Close gaps inside strokes; open to drop pepper noise
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ell_big, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  ell_small, iterations=1)

    # Remove tiny components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cleaned = np.zeros_like(mask)
    min_area = int(0.0003 * H * W)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    return cleaned

# ---------------- skeletonization (no skimage; use ximgproc if available) ----------------
def skeletonize_bin(bin255):
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        th = cv2.ximgproc.thinning(bin255, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
        return (th > 0)
    # Morphological skeleton fallback
    img = (bin255 > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    while True:
        eroded = cv2.erode(img, element)
        temp = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, temp)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return (skel > 0)

def prune_skeleton(skel_bool, iterations=2):
    sk = skel_bool.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    for _ in range(iterations):
        neigh = convolve(sk, kernel, mode="constant", cval=0) - sk
        endpoints_mask = ((sk == 1) & (neigh == 1))
        if not np.any(endpoints_mask):
            break
        sk[endpoints_mask] = 0
    return sk.astype(bool)

def endpoints_and_branches(skel_bool):
    sk = skel_bool.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    neigh = convolve(sk, kernel, mode="constant", cval=0) - sk
    endpoints = int(np.sum((sk == 1) & (neigh == 1)))
    branches  = int(np.sum((sk == 1) & (neigh >= 3)))
    return endpoints, branches

# ---------------- enclosed-hole (O) detector ----------------
def hole_metrics(comp_mask255):
    H, W = comp_mask255.shape
    # Close small gaps to make an "open O" become a closed ring
    k_close = max(3, int(round(min(H, W) * 0.028)))
    k_close = k_close + 1 if k_close % 2 == 0 else k_close
    ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close))
    closed = cv2.morphologyEx(comp_mask255, cv2.MORPH_CLOSE, ell, iterations=1)

    # Background components inside ROI that DO NOT touch the ROI border are holes
    bg = (closed == 0).astype(np.uint8) * 255
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)

    holes = 0
    holes_area = 0
    for lab in range(1, num):
        x, y, w, h, area = stats[lab]
        touches_border = (x == 0 or y == 0 or x + w == W or y + h == H)
        if touches_border:
            continue
        holes += 1
        holes_area += int(area)

    comp_area = int(cv2.countNonZero(closed))
    denom = comp_area + holes_area if (comp_area + holes_area) > 0 else 1
    hole_ratio = holes_area / float(denom)
    return holes, hole_ratio

# ---------------- line-based X check (no Hough; uses LSD with true intersection) ----------------
def _ccw(A, B, C):
    return (C[1]-A[1])*(B[0]-A[0]) > (B[1]-A[1])*(C[0]-A[0])

def segments_intersect(x1,y1,x2,y2,u1,v1,u2,v2):
    A = (x1,y1); B = (x2,y2); C = (u1,v1); D = (u2,v2)
    return _ccw(A,C,D) != _ccw(B,C,D) and _ccw(A,B,C) != _ccw(A,B,D)

def has_two_intersecting_lines(bgr_roi, mask_roi):
    if not hasattr(cv2, "createLineSegmentDetector"):
        return False
    gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 12 or w < 12:
        return False

    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
    out = lsd.detect(gray)
    if out is None or out[0] is None:
        return False
    lines = out[0].reshape(-1, 4)

    minside = min(h, w)
    min_len = max(0.28 * minside, 10)  # reasonably long
    good = []
    for x1, y1, x2, y2 in lines:
        L = float(np.hypot(x2 - x1, y2 - y1))
        if L < min_len:
            continue
        # require good overlap with component mask
        tmp = np.zeros((h, w), np.uint8)
        cv2.line(tmp, (int(x1), int(y1)), (int(x2), int(y2)), 255, 1)
        overlap = np.count_nonzero((tmp > 0) & (mask_roi > 0))
        total = np.count_nonzero(tmp > 0)
        if total == 0 or overlap / total < 0.65:
            continue
        good.append((x1, y1, x2, y2, L))

    if len(good) < 2:
        return False
    good.sort(key=lambda t: -t[4])
    good = good[:8]  # limit pairs

    for i in range(len(good)):
        x1, y1, x2, y2, L1 = good[i]
        v1 = np.array([x2 - x1, y2 - y1], dtype=np.float32)
        a1 = np.degrees(np.arctan2(v1[1], v1[0]))
        for j in range(i + 1, len(good)):
            u1, v1y, u2, v2y, L2 = good[j]
            v2 = np.array([u2 - u1, v2y - v1y], dtype=np.float32)
            a2 = np.degrees(np.arctan2(v2[1], v2[0]))
            dang = abs((a1 - a2 + 180) % 180 - 90)  # deviation from 90°
            if dang > 35:  # roughly orthogonal
                continue
            if segments_intersect(x1, y1, x2, y2, u1, v1y, u2, v2y):
                return True
    return False

# ---------------- classification ----------------
def classify_component(comp_mask255, roi_bgr):
    # 1) O filter via enclosed holes (relaxed threshold)
    holes, hole_ratio = hole_metrics(comp_mask255)
    if holes >= 1 and hole_ratio >= 0.18:
        return False  # it's an O

    # 2) Skeleton cues
    skel = skeletonize_bin(comp_mask255)
    prune_iters = max(1, int(round(min(comp_mask255.shape) * 0.003)))
    skel = prune_skeleton(skel, iterations=prune_iters)
    endpoints, branches = endpoints_and_branches(skel)
    is_x_skel = (branches >= 1 and endpoints >= 4)  # typical X has ~4 endpoints

    # 3) LSD intersecting long segments (if available)
    is_x_lsd = has_two_intersecting_lines(roi_bgr, comp_mask255)

    # Final decision: be robust but not overly strict
    return bool(is_x_skel or is_x_lsd)

# ---------------- per-image counting ----------------
def count_x_in_image(img_path):
    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    mask = colored_strokes_mask(bgr)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    x_count = 0
    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area < 500:
            continue
        x, y, w, h, _ = stats[lab]
        comp = np.zeros((h, w), np.uint8)
        comp[labels[y:y+h, x:x+w] == lab] = 255
        roi_bgr = bgr[y:y+h, x:x+w]
        if classify_component(comp, roi_bgr):
            x_count += 1
    return x_count

# ---------------- GT loader (filename or by index) ----------------
def normalize_name(name):
    return os.path.basename(str(name)).strip().lower()

def load_ground_truth(csv_path, expected_names, fallback_by_index=True):
    if not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)

    str_cols = [c for c in df.columns if df[c].dtype == object]
    num_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]

    best_col, best_overlap = None, -1
    for c in str_cols:
        vals = set(normalize_name(v) for v in df[c].values)
        overlap = len(vals & expected_names)
        if overlap > best_overlap:
            best_overlap, best_col = overlap, c

    pref = [c for c in num_cols if any(k in c.lower() for k in ["x", "count", "target", "label"])]
    num_col = pref[0] if pref else (num_cols[0] if num_cols else None)

    gt_map = {}
    if best_col is not None and num_col is not None and best_overlap > 0:
        for _, row in df.iterrows():
            try:
                gt_map[normalize_name(row[best_col])] = int(row[num_col])
            except Exception:
                pass
        return gt_map

    # Fallback: map by row order (game1 -> first row, etc.)
    if fallback_by_index and num_col is not None:
        vals = df[num_col].astype(int).tolist()
        for i, val in enumerate(vals, start=1):
            gt_map[normalize_name(f"game{i}.png")] = val
    return gt_map

# ---------------- main ----------------
def main():
    try:
        user_in = input("How many images to check (1-10)? Press Enter for all: ").strip()
    except EOFError:
        user_in = ""
    n = 10 if user_in == "" else max(1, min(10, int(user_in))) if user_in.isdigit() else 10

    names = [f"game{i}.png" for i in range(1, n + 1)]
    expected = set(normalize_name(x) for x in names)

    gt_path = os.path.join(DATA_DIR, "results.csv")
    gt_map = load_ground_truth(gt_path, expected)

    errs = []
    for fname in names:
        fpath = os.path.join(DATA_DIR, fname)
        if not os.path.exists(fpath):
            print(f"[WARN] Missing: {fname}")
            continue
        pred = count_x_in_image(fpath)
        key = normalize_name(fname)
        if key in gt_map:
            gt = int(gt_map[key])
            err = abs(pred - gt)
            errs.append(err)
            print(f"{fname}: predicted_x={pred} | gt={gt} | abs_err={err}")
        else:
            print(f"{fname}: predicted_x={pred} | gt=NA")

    if errs:
        mae = float(np.mean(errs))
        print(f"\nMAE over {len(errs)} images: {mae:.3f}")
    else:
        if os.path.exists(gt_path):
            print("\nCould not match images to results.csv; printed predictions only.")
        else:
            print("\nresults.csv not found; printed predictions only.")

if __name__ == "__main__":
    main()