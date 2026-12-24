#!/usr/bin/env python3
"""
eval_external_dataset.py — External silhouette dataset adapter (Kimia-99 / Swedish Leaf / folder-structured).

Supports:
  1) Standard folder layout: <root>/<class_name>/*.png|*.tif|*.bmp|*.gif
  2) Kimia-99 flat layout: <root>/trainimage<class>_<idx>.png (9 classes x 11 = 99 shapes)
  3) Swedish Leaf flat layout: <root>/l<class>nr<idx>.tif (15 classes x 75 = 1,125 shapes)

Evaluates libgeo60.so (Off, Conservative, Moderate), FD-128B, and Radial-128B
(LOO Top-1 & Bullseye/Top-2*per_class) with optional deterministic Otsu binarization,
centered canvas normalization (e.g. 256x256), and 0-clipping verification.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

DEFAULT_REPO = Path(os.environ.get("GEO60_REPO", "."))
if str(DEFAULT_REPO / "python") not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO / "python"))

from geo60 import AlignedBank, Geo60, PruneMode  # noqa: E402


def _longest_outer_contour(mask_u8: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((1, 2), dtype=np.float64)
    c = max(contours, key=cv2.contourArea)
    return c[:, 0, :].astype(np.float64)


def _resample_contour(pts: np.ndarray, n_pts: int) -> np.ndarray:
    if len(pts) < 3:
        return np.zeros((n_pts, 2), dtype=np.float64)
    closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(closed, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = cum[-1]
    if total <= 1e-9:
        return np.zeros((n_pts, 2), dtype=np.float64)
    t_new = np.linspace(0.0, total, n_pts, endpoint=False)
    return np.column_stack([np.interp(t_new, cum, closed[:, 0]), np.interp(t_new, cum, closed[:, 1])])


def encode_fd_128(mask_u8: np.ndarray) -> np.ndarray:
    pts = _longest_outer_contour(mask_u8)
    rs = _resample_contour(pts, 256)
    z = (rs[:, 0] - np.mean(rs[:, 0])) + 1j * (rs[:, 1] - np.mean(rs[:, 1]))
    spec = np.fft.fft(z)
    f1 = abs(spec[1]) + 1e-9
    mag = np.abs(spec[2:66]) / f1
    lin = np.clip(np.round(mag * 255.0), 0, 255).astype(np.uint8)
    log_m = np.log1p(mag * 16.0) / np.log1p(16.0)
    log_u8 = np.clip(np.round(log_m * 255.0), 0, 255).astype(np.uint8)
    return np.concatenate([lin, log_u8])


def encode_radial_128(mask_u8: np.ndarray) -> np.ndarray:
    pts = _longest_outer_contour(mask_u8)
    rs = _resample_contour(pts, 128)
    cx, cy = np.mean(rs[:, 0]), np.mean(rs[:, 1])
    radii = np.hypot(rs[:, 0] - cx, rs[:, 1] - cy)
    max_r = np.max(radii) + 1e-9
    norm = radii / max_r
    peak = int(np.argmax(norm))
    aligned = np.roll(norm, -peak)
    return np.clip(np.round(aligned * 255.0), 0, 255).astype(np.uint8)


def binarize_and_normalize(
    img: np.ndarray,
    *,
    thresh: int,
    use_otsu: bool,
    invert: bool,
    canvas: int,
    pad_frac: float = 0.85,
) -> Tuple[np.ndarray, bool]:
    if use_otsu:
        _, bin_img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        bin_img = ((img > thresh).astype(np.uint8)) * 255
    if invert:
        bin_img = 255 - bin_img
    if canvas <= 0:
        clipped = bool(
            np.any(bin_img[0, :]) or np.any(bin_img[-1, :]) or np.any(bin_img[:, 0]) or np.any(bin_img[:, -1])
        )
        return bin_img, clipped

    ys, xs = np.where(bin_img > 0)
    out = np.zeros((canvas, canvas), dtype=np.uint8)
    if len(ys) == 0:
        return out, False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = bin_img[y0:y1, x0:x1]
    ch, cw = crop.shape
    target = max(1, int(round(canvas * pad_frac)))
    scale = min(target / float(cw), target / float(ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    oy = (canvas - nh) // 2
    ox = (canvas - nw) // 2
    out[oy : oy + nh, ox : ox + nw] = resized
    clipped = bool(
        np.any(out[0, :]) or np.any(out[-1, :]) or np.any(out[:, 0]) or np.any(out[:, -1])
    )
    return out, clipped


def load_dataset(
    root: Path,
    binarize_thresh: int = 127,
    use_otsu: bool = False,
    invert: bool = False,
    canvas: int = 0,
) -> Tuple[List[np.ndarray], np.ndarray, List[str], int]:
    exts = {".png", ".tif", ".tiff", ".bmp", ".gif"}
    flat_kimia = sorted([f for f in root.iterdir() if f.is_file() and f.suffix.lower() in exts and re.match(r"trainimage\d+_\d+", f.stem, flags=re.IGNORECASE)])
    flat_leaf = sorted([f for f in root.iterdir() if f.is_file() and f.suffix.lower() in exts and re.match(r"l\d+nr\d+", f.stem, flags=re.IGNORECASE)])
    subdirs = sorted([p for p in root.iterdir() if p.is_dir()])
    masks: List[np.ndarray] = []
    labels: List[int] = []
    class_names: List[str] = []
    clipped_count = 0

    def _add_file(f: Path, label_id: int) -> None:
        nonlocal clipped_count
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            return
        m, cl = binarize_and_normalize(
            img, thresh=binarize_thresh, use_otsu=use_otsu, invert=invert, canvas=canvas
        )
        clipped_count += int(cl)
        masks.append(m)
        labels.append(label_id)

    if flat_kimia:
        cls_map: Dict[str, int] = {}
        for f in flat_kimia:
            m_re = re.match(r"trainimage(\d+)_\d+", f.stem, flags=re.IGNORECASE)
            assert m_re is not None
            cname = f"class_{m_re.group(1)}"
            if cname not in cls_map:
                cls_map[cname] = len(class_names)
                class_names.append(cname)
            _add_file(f, cls_map[cname])
    elif flat_leaf:
        cls_map = {}
        for f in flat_leaf:
            m_re = re.match(r"l(\d+)nr\d+", f.stem, flags=re.IGNORECASE)
            assert m_re is not None
            cname = f"leaf_{int(m_re.group(1)):02d}"
            if cname not in cls_map:
                cls_map[cname] = len(class_names)
                class_names.append(cname)
            _add_file(f, cls_map[cname])
    elif subdirs:
        for sdir in subdirs:
            files = sorted([f for f in sdir.rglob("*") if f.is_file() and f.suffix.lower() in exts])
            if not files:
                continue
            cid = len(class_names)
            class_names.append(sdir.name)
            for f in files:
                _add_file(f, cid)

    return masks, np.array(labels, dtype=np.int32), class_names, clipped_count


def eval_loo_and_bullseye(dmat: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    n = len(labels)
    _, counts = np.unique(labels, return_counts=True)
    per_cls = int(np.min(counts))
    bull_k = min(n, 2 * per_cls)

    d_loo = dmat.astype(np.int64).copy()
    np.fill_diagonal(d_loo, 10**12)
    top1 = float(np.mean(labels[np.argmin(d_loo, axis=1)] == labels)) * 100.0

    d_b = dmat.astype(np.int64)
    order = np.argpartition(d_b, kth=bull_k - 1, axis=1)[:, :bull_k]
    hits = sum(int(np.sum(labels[order[i]] == labels[i])) for i in range(n))
    bullseye = (100.0 * hits) / float(n * per_cls)
    return round(top1, 2), round(bullseye, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Geo60 vs FD-128B & Radial-128B on external silhouette dataset")
    ap.add_argument("--root", type=str, required=True, help="Dataset root directory")
    ap.add_argument("--thresh", type=int, default=127, help="Binarization threshold (ignored if --otsu)")
    ap.add_argument("--otsu", action="store_true", help="Use deterministic Otsu thresholding")
    ap.add_argument("--invert", action="store_true", help="Invert mask polarity (foreground=dark)")
    ap.add_argument("--canvas", type=int, default=0, help="Optional centered square canvas size (e.g. 256)")
    ap.add_argument("--lib", type=str, default="", help="Optional path to libgeo60.so")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON output")
    args = ap.parse_args()

    masks, labels, class_names, clipped = load_dataset(
        Path(args.root),
        binarize_thresh=args.thresh,
        use_otsu=args.otsu,
        invert=args.invert,
        canvas=args.canvas,
    )
    n = len(masks)
    if n == 0:
        raise RuntimeError(f"No images found under {args.root}")

    geo = Geo60(lib_path=args.lib if args.lib else None)
    bank_geo = AlignedBank(n)
    assert bank_geo.data.ctypes.data % 64 == 0
    bank_fd = np.empty((n, 128), dtype=np.uint8)
    bank_rad = np.empty((n, 128), dtype=np.uint8)
    for i, m in enumerate(masks):
        assert bank_geo.data[i].ctypes.data % 64 == 0
        geo.encode_128(m, out=bank_geo.data[i])
        bank_fd[i] = encode_fd_128(m)
        bank_rad[i] = encode_radial_128(m)

    _, counts = np.unique(labels, return_counts=True)
    per_cls = int(np.min(counts))
    bull_k = min(n, 2 * per_cls)

    res: dict = {
        "n_images": n,
        "n_classes": len(class_names),
        "per_class_min": per_cls,
        "bullseye_k": bull_k,
        "binarize": "otsu" if args.otsu else f"thresh_{args.thresh}",
        "invert": bool(args.invert),
        "canvas": int(args.canvas),
        "clipped_count": int(clipped),
    }

    dmat_off = None
    dmat_cons = None
    for mname, pm in (("off", PruneMode.OFF), ("conservative", PruneMode.CONSERVATIVE), ("moderate", PruneMode.MODERATE)):
        dmat, pruned = geo.pairwise_matrix_128(bank_geo, prune_mode=pm)
        if mname == "off":
            dmat_off = dmat
        elif mname == "conservative":
            dmat_cons = dmat
        t1, bull = eval_loo_and_bullseye(dmat, labels)
        res[f"geo60_{mname}"] = {
            "top1_pct": t1,
            "bullseye_pct": bull,
            "pruned_pairs": int(pruned),
            "pruned_pct": round(100.0 * pruned / float(n * n), 2),
        }

    if dmat_off is not None and dmat_cons is not None:
        imp_pruned = 0
        true_pruned = 0
        for q in range(n):
            top_off = set(np.argsort(dmat_off[q], kind="stable")[:bull_k].tolist())
            top_con = set(np.argsort(dmat_cons[q], kind="stable")[:bull_k].tolist())
            for c in top_off - top_con:
                if labels[c] != labels[q]:
                    imp_pruned += 1
                else:
                    true_pruned += 1
        res["conservative_vs_off_bullseye"] = {
            "impostors_pruned_out": imp_pruned,
            "true_class_pruned_out": true_pruned,
        }

    dmat_fd = np.abs(bank_fd[:, None, :].astype(np.int16) - bank_fd[None, :, :].astype(np.int16)).sum(axis=2)
    t1_fd, bull_fd = eval_loo_and_bullseye(dmat_fd, labels)
    res["fd_128b"] = {"top1_pct": t1_fd, "bullseye_pct": bull_fd}

    dmat_rad = np.abs(bank_rad[:, None, :].astype(np.int16) - bank_rad[None, :, :].astype(np.int16)).sum(axis=2)
    t1_rad, bull_rad = eval_loo_and_bullseye(dmat_rad, labels)
    res["radial_128b"] = {"top1_pct": t1_rad, "bullseye_pct": bull_rad}

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
