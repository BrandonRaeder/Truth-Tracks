"""MIT. Compiled (numba) kernels used by tools/perf_patches_v1.py. Kept in their own rarely edited module so numba's
on-disk cache stays valid. Every kernel performs exactly the arithmetic of the numpy code it replaces, element by
element in the same order (no fastmath: no reassociation, no fused multiply-adds), so results are bit-identical.
"""
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def segment_hpass(x, ah):
    """surface_classes.segment_filter horizontal recurrences (forward then backward) per row; x H x W x C float32."""
    H, W, C = x.shape
    for r in prange(H):
        for j in range(1, W):
            c = ah[r, j - 1]
            for k in range(C):
                x[r, j, k] += c * (x[r, j - 1, k] - x[r, j, k])
        for j in range(W - 2, -1, -1):
            c = ah[r, j]
            for k in range(C):
                x[r, j, k] += c * (x[r, j + 1, k] - x[r, j, k])


@njit(parallel=True, cache=True)
def segment_vpass(x, av):
    """surface_classes.segment_filter vertical recurrences per column."""
    H, W, C = x.shape
    for w in prange(W):
        for r in range(1, H):
            c = av[r - 1, w]
            for k in range(C):
                x[r, w, k] += c * (x[r - 1, w, k] - x[r, w, k])
        for r in range(H - 2, -1, -1):
            c = av[r, w]
            for k in range(C):
                x[r, w, k] += c * (x[r + 1, w, k] - x[r, w, k])


@njit(parallel=True, cache=True)
def exemplar_prefilter(ok, hole, ring, offs, max_hole_miss, max_ring_miss):
    """imagery_deghost_v1.fill_region candidate offsets passing the clean-source / clean-ring tests (exact integer miss
    counts with early exit; ok: flattened bool mask, hole / ring: flat pixel indices, offs: flat offsets)."""
    keep = np.zeros(offs.shape[0], np.bool_)
    for k in prange(offs.shape[0]):
        b = offs[k]; miss = 0; good = True
        for p in hole:
            if not ok[p + b]:
                miss += 1
                if miss > max_hole_miss:
                    good = False
                    break
        if good:
            miss = 0
            for p in ring:
                if not ok[p + b]:
                    miss += 1
                    if miss > max_ring_miss:
                        good = False
                        break
        keep[k] = good
    return keep
