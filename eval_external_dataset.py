#!/usr/bin/env python3
"""
eval_external_dataset.py — Phase 6 external dataset adapter (Kimia-99 / Swedish Leaf / folder-structured).

Supports:
  1) Standard folder layout: <root>/<class_name>/*.png|*.tif|*.bmp|*.gif
  2) Kimia-99 flat layout: <root>/trainimage<class>_<idx>.png (9 classes x 11 = 99 shapes)

Evaluates libgeo60.so (Off, Conservative, Moderate) and FD-128B (LOO Top-1 & Bullseye/Top-K).
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

DEFAULT_REPO = Path(os.environ.get("GEO60_REPO", "."))
if str(DEFAULT_REPO / "python") not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO / "python"))

from geo60 import AlignedBank, Geo60, PRUNED_DISTANCE, PruneMode  # noqa: E402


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


def load_dataset(root: Path, binarize_thresh: int = 127, invert: bool = False) -> Tuple[List[np.ndarray], np.ndarray, List[str]]:
    exts = {".png", ".tif", ".tiff", ".bmp", ".gif"}
    flat_kimia = sorted([f for f in root.iterdir() if f.is_file() and f.suffix.lower() in exts and re.match(r"trainimage\d+_\d+", f.stem, flags=re.IGNORECASE)])
    subdirs = sorted([p for p in root.iterdir() if p.is_dir()])
    masks: List[np.ndarray] = []
    labels: List[int] = []
    class_names: List[str] = []

    if flat_kimia:
        cls_map = {}
        for f in flat_kimia:
            m_re = re.match(r"trainimage(\d+)_\d+", f.stem, flags=re.IGNORECASE)
            assert m_re is not None
            cname = f"class_{m_re.group(1)}"
            if cname not in cls_map:
                cls_map[cname] = len(class_names)
                class_names.append(cname)
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            m = (img > binarize_thresh).astype(np.uint8) * 255
            if invert:
                m = 255 - m
            masks.append(m)
            labels.append(cls_map[cname])
    elif subdirs:
        for sdir in subdirs:
            files = sorted([f for f in sdir.iterdir() if f.is_file() and f.suffix.lower() in exts])
            if not files:
                continue
            class_names.append(sdir.name)
            for f in files:
                img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                m = (img > binarize_thresh).astype(np.uint8) * 255
                if invert:
                    m = 255 - m
                masks.append(m)
                labels.append(len(class_names) - 1)

    return masks, np.array(labels, dtype=np.int32), class_names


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
    ap = argparse.ArgumentParser(description="Evaluate Geo60 vs FD-128B on external silhouette dataset")
    ap.add_argument("--root", type=str, required=True, help="Dataset root directory")
    ap.add_argument("--thresh", type=int, default=127, help="Binarization threshold")
    ap.add_argument("--invert", action="store_true", help="Invert mask polarity (foreground=dark)")
    ap.add_argument("--lib", type=str, default="", help="Optional path to libgeo60.so")
    ap.add_argument("--json-out", type=str, default="", help="Optional path to write JSON output path")
    args = ap.parse_args()

    masks, labels, class_names = load_dataset(Path(args.root), binarize_thresh=args.thresh, invert=args.invert)
    n = len(masks)
    if n == 0:
        raise RuntimeError(f"No images found under {args.root}")

    geo = Geo60(lib_path=args.lib if args.lib else None)
    bank_geo = AlignedBank(n)
    assert bank_geo.data.ctypes.data % 64 == 0
    bank_fd = np.empty((n, 128), dtype=np.uint8)
    for i, m in enumerate(masks):
        assert bank_geo.data[i].ctypes.data % 64 == 0
        geo.encode_128(m, out=bank_geo.data[i])
        bank_fd[i] = encode_fd_128(m)

    res = {
        "root": str(args.root),
        "n_images": n,
        "n_classes": len(class_names),
        "binarize_thresh": args.thresh,
        "invert": bool(args.invert),
    }
    for mname, pm in (("off", PruneMode.OFF), ("conservative", PruneMode.CONSERVATIVE), ("moderate", PruneMode.MODERATE)):
        dmat, pruned = geo.pairwise_matrix_128(bank_geo, prune_mode=pm)
        t1, bull = eval_loo_and_bullseye(dmat, labels)
        res[f"geo60_{mname}"] = {"top1_pct": t1, "bullseye_pct": bull, "pruned_pairs": int(pruned)}

    dmat_fd = np.abs(bank_fd[:, None, :].astype(np.int16) - bank_fd[None, :, :].astype(np.int16)).sum(axis=2)
    t1_fd, bull_fd = eval_loo_and_bullseye(dmat_fd, labels)
    res["fd_128b"] = {"top1_pct": t1_fd, "bullseye_pct": bull_fd}

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
