#!/usr/bin/env python3
"""
End-to-end quickstart against the bundled blackbox binary `bin/linux-x86_64/libgeo60.so`:
  1. Synthesize 256x256 binary silhouettes (circle, ring, cross, L-bracket).
  2. Encode them into a 64-byte-aligned 128-byte descriptor bank.
  3. Query a rotated (127 deg) & scaled (0.85x) L-bracket and report Top-1 match + native latency.

Run directly (zero compilation required on Linux x86_64):
  python3 examples/quickstart.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from geo60 import Geo60, PruneMode  # noqa: E402


def draw_circle(n: int = 256, r: float = 72.0) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    c = n * 0.5
    return (((xx - c) ** 2 + (yy - c) ** 2) <= r * r).astype(np.uint8) * 255


def draw_ring(n: int = 256, r_out: float = 76.0, r_in: float = 36.0) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    c = n * 0.5
    d2 = (xx - c) ** 2 + (yy - c) ** 2
    return ((d2 <= r_out * r_out) & (d2 >= r_in * r_in)).astype(np.uint8) * 255


def draw_cross(n: int = 256, arm: float = 78.0, half_w: float = 18.0) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n]
    c = n * 0.5
    dx, dy = np.abs(xx - c), np.abs(yy - c)
    return (((dx <= half_w) & (dy <= arm)) | ((dy <= half_w) & (dx <= arm))).astype(np.uint8) * 255


def draw_l_bracket(n: int = 256, deg: float = 0.0, scale: float = 1.0) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    c = n * 0.5
    rad = math.radians(-deg)
    ca, sa = math.cos(rad), math.sin(rad)
    dx = (xx - c) / scale
    dy = (yy - c) / scale
    rx = dx * ca - dy * sa
    ry = dx * sa + dy * ca
    stem = (rx >= -48.0) & (rx <= -14.0) & (ry >= -66.0) & (ry <= 66.0)
    foot = (rx >= -48.0) & (rx <= 58.0) & (ry >= 30.0) & (ry <= 66.0)
    return (stem | foot).astype(np.uint8) * 255


def main() -> None:
    engine = Geo60()
    print(f"Loaded {engine.lib_path.relative_to(REPO_ROOT)} | AVX2 runtime active: {engine.has_avx2}")

    labels = ["circle", "ring", "cross", "l_bracket"]
    bank_masks = [draw_circle(), draw_ring(), draw_cross(), draw_l_bracket(deg=0.0, scale=1.0)]
    bank = engine.encode_bank(bank_masks)

    # Query: L-bracket rotated 127 deg and scaled to 0.85x
    query_mask = draw_l_bracket(deg=127.0, scale=0.85)
    query_desc = engine.encode_128(query_mask)

    best_idx, best_dist = engine.search_top1_128(query_desc, bank, prune_mode=PruneMode.CONSERVATIVE)
    enc_us = engine.bench_encode_us(query_mask, reps=25)

    print(f"\nQuery (l_bracket @ 127 deg, 0.85x) -> Top-1 match: '{labels[best_idx]}' (dist={best_dist})")
    print(f"Native single-core encode latency: {enc_us:.1f} us/mask")
    for lbl, desc in zip(labels, bank.data):
        d = engine.distance_128(query_desc, desc, prune_mode=PruneMode.OFF)
        print(f"  dist(query, {lbl:<10s}) = {d}")


if __name__ == "__main__":
    main()
