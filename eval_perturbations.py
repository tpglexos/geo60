#!/usr/bin/env python3
"""
eval_perturbations.py — Phase 3 stress evaluation on dirty masks and topology flips.

Evaluates a deterministic subset (seed=2026, 2 shapes/class = 140 queries, plus
targeted solid-only and holed-only subsets for topology flips) against the
intact clean 1,400-shape MPEG-7 gallery.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

DEFAULT_REPO = Path(os.environ.get("GEO60_REPO", "."))
if str(DEFAULT_REPO / "python") not in sys.path:
    sys.path.insert(0, str(DEFAULT_REPO / "python"))

from geo60 import AlignedBank, Geo60, PRUNED_DISTANCE, PruneMode  # noqa: E402

sys.path.insert(0, "/tmp/geo60_v012_probe")
from eval_baselines_128b import encode_fd_128  # noqa: E402


def count_holes(mask_u8: np.ndarray) -> int:
    contours, hier = cv2.findContours(mask_u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return 0
    # hier[0][i][3] >= 0 means it has a parent -> internal hole
    return int(np.sum(hier[0][:, 3] >= 0))


def morph_dilate(mask: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return (cv2.dilate(mask, k) > 0).astype(np.uint8) * 255


def morph_erode(mask: np.ndarray, r: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    out = (cv2.erode(mask, k) > 0).astype(np.uint8) * 255
    return out if np.any(out) else mask.copy()


def border_speckle(mask: np.ndarray, rng: np.random.Generator, frac: float = 0.01) -> np.ndarray:
    out = mask.copy()
    k = np.ones((3, 3), np.uint8)
    band = (cv2.dilate(out, k) ^ cv2.erode(out, k)) > 0
    ys, xs = np.where(band)
    if len(ys) == 0:
        return out
    n_flip = max(1, int(round(len(ys) * frac)))
    sel = rng.choice(len(ys), size=min(n_flip, len(ys)), replace=False)
    out[ys[sel], xs[sel]] = 255 - out[ys[sel], xs[sel]]
    return out


def occlude_edge(mask: np.ndarray, rng: np.random.Generator, area_frac: float) -> np.ndarray:
    out = mask.copy()
    ys, xs = np.where(out > 0)
    if len(ys) == 0:
        return out
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    edge = int(rng.integers(0, 4))
    if edge == 0:  # top
        cut_h = max(1, int(round(bh * area_frac)))
        out[y0 : y0 + cut_h, x0 : x1 + 1] = 0
    elif edge == 1:  # bottom
        cut_h = max(1, int(round(bh * area_frac)))
        out[max(y0, y1 - cut_h + 1) : y1 + 1, x0 : x1 + 1] = 0
    elif edge == 2:  # left
        cut_w = max(1, int(round(bw * area_frac)))
        out[y0 : y1 + 1, x0 : x0 + cut_w] = 0
    else:  # right
        cut_w = max(1, int(round(bw * area_frac)))
        out[y0 : y1 + 1, max(x0, x1 - cut_w + 1) : x1 + 1] = 0
    return out if np.any(out) else mask.copy()


def punch_holes(mask: np.ndarray, rng: np.random.Generator, n_holes: int, size_px: int) -> np.ndarray:
    out = mask.copy()
    # Erode so we punch strictly inside the silhouette
    k = np.ones((size_px + 4, size_px + 4), np.uint8)
    interior = cv2.erode(out, k) > 0
    ys, xs = np.where(interior)
    if len(ys) == 0:
        return out
    half = size_px // 2
    for _ in range(n_holes):
        idx = int(rng.integers(0, len(ys)))
        cy, cx = int(ys[idx]), int(xs[idx])
        out[max(0, cy - half) : cy - half + size_px, max(0, cx - half) : cx - half + size_px] = 0
    return out if np.any(out) else mask.copy()


def fissure_hole(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    contours, hier = cv2.findContours(out, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return out
    hole_idxs = [i for i in range(len(contours)) if hier[0][i][3] >= 0]
    if not hole_idxs:
        return out
    # Pick largest hole and cut a 2px fissure to the nearest exterior pixel
    h_idx = max(hole_idxs, key=lambda i: cv2.contourArea(contours[i]))
    hc = contours[h_idx][:, 0, :]
    hy, hx = int(np.mean(hc[:, 1])), int(np.mean(hc[:, 0]))
    # Find nearest background pixel outside the bounding hull of the whole shape
    # Raycast in 4 cardinal directions from hole centroid and pick shortest exit
    h, w = out.shape
    best_end = None
    best_len = 10**9
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        y, x = hy, hx
        saw_fg = False
        steps = 0
        while 0 <= y < h and 0 <= x < w:
            if out[y, x] > 0:
                saw_fg = True
            elif saw_fg:
                if steps < best_len:
                    best_len = steps
                    best_end = (x, y)
                break
            y += dy
            x += dx
            steps += 1
    if best_end is not None:
        cv2.line(out, (hx, hy), best_end, 0, thickness=2)
    return out if np.any(out) else mask.copy()


def rotate_and_scale(mask: np.ndarray, angle_deg: float, scale: float) -> np.ndarray:
    h, w = mask.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, scale)
    rot = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return (rot > 0).astype(np.uint8) * 255


def rotate_and_scale_512(
    mask: np.ndarray, angle_deg: float, scale: float, use_linear: bool = False
) -> Tuple[np.ndarray, bool]:
    """Rotate/scale inside a centered 512x512 canvas and report whether any fg pixel hit the border."""
    h, w = mask.shape
    canvas = np.zeros((512, 512), dtype=np.uint8)
    y0, x0 = (512 - h) // 2, (512 - w) // 2
    canvas[y0 : y0 + h, x0 : x0 + w] = mask
    m = cv2.getRotationMatrix2D((256.0, 256.0), angle_deg, scale)
    flag = cv2.INTER_LINEAR if use_linear else cv2.INTER_NEAREST
    rot = cv2.warpAffine(canvas, m, (512, 512), flags=flag, borderValue=0)
    out = ((rot > 127) if use_linear else (rot > 0)).astype(np.uint8) * 255
    clipped = bool(
        np.any(out[0, :]) or np.any(out[-1, :]) or np.any(out[:, 0]) or np.any(out[:, -1])
    )
    return out, clipped


def eval_queries(
    geo: Geo60,
    q_masks: List[np.ndarray],
    q_indices: np.ndarray,
    gallery_geo: AlignedBank,
    gallery_fd: np.ndarray,
    labels: np.ndarray,
) -> dict:
    nq = len(q_masks)
    q_geo = AlignedBank(nq)
    assert q_geo.data.ctypes.data % 64 == 0
    assert gallery_geo.data.ctypes.data % 64 == 0
    q_fd = np.empty((nq, 128), dtype=np.uint8)
    for i, m in enumerate(q_masks):
        assert q_geo.data[i].ctypes.data % 64 == 0
        geo.encode_128(m, out=q_geo.data[i])
        q_fd[i] = encode_fd_128(m)

    # Leave-one-out: mask out self index so we test nearest neighbor retrieval,
    # while separately computing self-distance to the clean clone.
    self_dists = []
    for i in range(nq):
        assert q_geo.data[i].ctypes.data % 64 == 0
        assert gallery_geo.data[q_indices[i]].ctypes.data % 64 == 0
        self_dists.append(geo.distance_128(q_geo.data[i], gallery_geo.data[q_indices[i]], PruneMode.OFF))

    out = {
        "n_queries": nq,
        "self_dist_mean": round(float(np.mean(self_dists)), 2),
        "self_dist_median": round(float(np.median(self_dists)), 2),
    }

    off_correct = np.zeros(nq, dtype=bool)
    for mode_name, pm in (("off", PruneMode.OFF), ("conservative", PruneMode.CONSERVATIVE), ("moderate", PruneMode.MODERATE)):
        # Use search_batch_128 with k=2 so if top-1 is self, we take top-2 (LOO)
        idxs, dists, _ = geo.search_batch_128(q_geo, gallery_geo, k=2, prune_mode=pm)
        pred_labels = np.empty(nq, dtype=np.int32)
        pruned_all = 0
        for i in range(nq):
            pick = 0
            if int(idxs[i, 0]) == int(q_indices[i]):
                pick = 1
            if int(dists[i, pick]) >= PRUNED_DISTANCE:
                pred_labels[i] = -1
                pruned_all += 1
            else:
                pred_labels[i] = labels[int(idxs[i, pick])]
        corr = pred_labels == labels[q_indices]
        if mode_name == "off":
            off_correct = corr
        else:
            out[f"false_rejects_{mode_name}"] = int(np.sum(off_correct & (~corr)))
        out[f"top1_{mode_name}_pct"] = round(float(np.mean(corr)) * 100.0, 2)
        out[f"zero_hits_{mode_name}"] = pruned_all

    # FD-128B LOO Top-1
    dmat_fd = np.abs(q_fd[:, None, :].astype(np.int16) - gallery_fd[None, :, :].astype(np.int16)).sum(axis=2)
    for i in range(nq):
        dmat_fd[i, q_indices[i]] = 10**9
    fd_pred = labels[np.argmin(dmat_fd, axis=1)]
    out["top1_fd128_pct"] = round(float(np.mean(fd_pred == labels[q_indices])) * 100.0, 2)
    return out


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=str, default="", help="Optional path to libgeo60.so")
    ap.add_argument("--json-out", type=str, default="", help="Optional JSON output path")
    args = ap.parse_args()

    d = np.load(os.environ.get("MPEG7_NPZ", "mpeg7_masks_256_packed.npz"), allow_pickle=True)
    packed = d["masks_packed"]
    labels = d["labels"].astype(np.int32)
    n = packed.shape[0]

    geo = Geo60(lib_path=args.lib if args.lib else None)
    masks_all = [np.unpackbits(packed[i], axis=1) * 255 for i in range(n)]
    gallery_geo = AlignedBank(n)
    gallery_fd = np.empty((n, 128), dtype=np.uint8)
    hole_counts = np.empty(n, dtype=np.int32)

    for i in range(n):
        geo.encode_128(masks_all[i], out=gallery_geo.data[i])
        gallery_fd[i] = encode_fd_128(masks_all[i])
        hole_counts[i] = count_holes(masks_all[i])

    rng = np.random.default_rng(2026)
    # 2 shapes per class across 70 classes = 140 queries
    q_idx_list: List[int] = []
    for c in range(70):
        c_idx = np.where(labels == c)[0]
        q_idx_list.extend(rng.choice(c_idx, size=2, replace=False).tolist())
    q_idx = np.array(q_idx_list, dtype=np.int32)

    solid_idx = np.where(hole_counts == 0)[0]
    holed_idx = np.where(hole_counts >= 1)[0]
    q_solid = rng.choice(solid_idx, size=min(140, len(solid_idx)), replace=False)
    q_holed = rng.choice(holed_idx, size=min(140, len(holed_idx)), replace=False)

    tests: List[Tuple[str, np.ndarray, Callable[[np.ndarray], np.ndarray]]] = [
        ("clean_140", q_idx, lambda m: m),
        ("dilate_1px", q_idx, lambda m: morph_dilate(m, 1)),
        ("erode_1px", q_idx, lambda m: morph_erode(m, 1)),
        ("dilate_2px", q_idx, lambda m: morph_dilate(m, 2)),
        ("erode_2px", q_idx, lambda m: morph_erode(m, 2)),
        ("speckle_1pct", q_idx, lambda m: border_speckle(m, rng, 0.01)),
        ("occlude_5pct", q_idx, lambda m: occlude_edge(m, rng, 0.05)),
        ("occlude_10pct", q_idx, lambda m: occlude_edge(m, rng, 0.10)),
        ("occlude_20pct", q_idx, lambda m: occlude_edge(m, rng, 0.20)),
        ("rot_17_scale_0.6", q_idx, lambda m: rotate_and_scale(m, 17.0, 0.6)),
        ("rot_53_scale_1.4_clipped_256", q_idx, lambda m: rotate_and_scale(m, 53.0, 1.4)),
        ("rot_53_scale_1.4", q_idx, lambda m: rotate_and_scale_512(m, 53.0, 1.4, False)[0]),
        ("rot_53_scale_1.4_linear", q_idx, lambda m: rotate_and_scale_512(m, 53.0, 1.4, True)[0]),
        ("rot_137_scale_1.0", q_idx, lambda m: rotate_and_scale_512(m, 137.0, 1.0, False)[0]),
        ("clean_solid_subset", q_solid, lambda m: m),
        ("punch_1_hole_3x3", q_solid, lambda m: punch_holes(m, rng, 1, 3)),
        ("punch_3_holes_5x5", q_solid, lambda m: punch_holes(m, rng, 3, 5)),
        ("clean_holed_subset", q_holed, lambda m: m),
        ("fissure_2px_holed", q_holed, lambda m: fissure_hole(m)),
    ]

    # Verify 0/1400 clipping across all 1400 shapes in 512x512 centered rotations (plus rot_17_scale_0.6 in 256x256)
    clip_checks = {}
    for cname, ang, sc in (("rot_17_scale_0.6", 17.0, 0.6), ("rot_53_scale_1.4", 53.0, 1.4), ("rot_137_scale_1.0", 137.0, 1.0)):
        c_cnt = 0
        for m in masks_all:
            if cname == "rot_17_scale_0.6":
                r = rotate_and_scale(m, ang, sc)
                c_cnt += int(np.any(r[0, :]) or np.any(r[-1, :]) or np.any(r[:, 0]) or np.any(r[:, -1]))
            else:
                _, cl = rotate_and_scale_512(m, ang, sc, False)
                c_cnt += int(cl)
        clip_checks[cname] = f"{c_cnt}/{len(masks_all)}"
    print("CLIP_CHECK_1400:", clip_checks)

    results = {}
    for name, idx_arr, fn in tests:
        qm = [fn(masks_all[i]) for i in idx_arr]
        results[name] = eval_queries(geo, qm, idx_arr, gallery_geo, gallery_fd, labels)

    results["_clip_checks_1400"] = clip_checks
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))
    print(f"{'Perturbation':<28} {'N':>4} {'Off%':>7} {'Cons%':>7} {'Mod%':>7} {'FD128%':>7} {'FR_C':>5} {'FR_M':>5} {'SelfMed':>8}")
    print("-" * 88)
    for name, r in results.items():
        if name.startswith("_"):
            continue
        print(
            f"{name:<28} {r['n_queries']:>4} {r['top1_off_pct']:>7.2f} {r['top1_conservative_pct']:>7.2f} "
            f"{r['top1_moderate_pct']:>7.2f} {r['top1_fd128_pct']:>7.2f} "
            f"{r['false_rejects_conservative']:>5} {r['false_rejects_moderate']:>5} {r['self_dist_median']:>8.1f}"
        )


if __name__ == "__main__":
    main()
