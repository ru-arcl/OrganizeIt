"""Shared XY footprint occupancy primitives for streamline v2."""

from __future__ import annotations

from typing import Dict

import numpy as np


XY_KEY_OFFSET = 1 << 19
XY_KEY_SHIFT = 20


def xy_keys(points: np.ndarray, cell: float) -> np.ndarray:
    pts = np.asarray(points)
    ij = np.floor(pts[:, :2] / float(cell)).astype(np.int64) + XY_KEY_OFFSET
    return np.unique((ij[:, 0] << XY_KEY_SHIFT) | ij[:, 1])


def xy_keys_per_point(points: np.ndarray, cell: float) -> np.ndarray:
    pts = np.asarray(points)
    ij = np.floor(pts[:, :2] / float(cell)).astype(np.int64) + XY_KEY_OFFSET
    return (ij[:, 0] << XY_KEY_SHIFT) | ij[:, 1]


def shared_cell_count(a_keys: np.ndarray, b_keys: np.ndarray) -> int:
    a = np.asarray(a_keys)
    b = np.asarray(b_keys)
    if a.size == 0 or b.size == 0:
        return 0
    return int(np.intersect1d(a, b, assume_unique=True).size)


def points_in_xy_footprint(points: np.ndarray, footprint_points: np.ndarray, cell: float) -> np.ndarray:
    pts = np.asarray(points)
    footprint_keys = xy_keys(footprint_points, cell)
    if footprint_keys.size == 0:
        return np.zeros(pts.shape[0], dtype=bool)
    keys = xy_keys_per_point(pts, cell)
    # xy_keys returns sorted-unique keys, so this is a binary search per point --
    # the plain-Python `key in set` loop this replaces ran once per point and made
    # the planner's dependency-graph rebuild the dominant cost of its search.
    return np.isin(keys, footprint_keys, assume_unique=False)


def xy_cell_zmax_arrays(points: np.ndarray, cell: float) -> tuple:
    """Sorted-unique cell keys and the max z in each -- the array form of xy_cell_zmax."""
    pts = np.asarray(points)
    if pts.shape[0] == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
    keys = xy_keys_per_point(pts, cell)
    unique, inverse = np.unique(keys, return_inverse=True)
    zmax = np.full(unique.shape[0], -np.inf, dtype=np.float64)
    np.maximum.at(zmax, inverse, pts[:, 2].astype(np.float64))
    return unique, zmax


def xy_cell_zmax(points: np.ndarray, cell: float) -> Dict[int, float]:
    pts = np.asarray(points)
    if pts.shape[0] == 0:
        return {}
    keys = xy_keys_per_point(pts, cell)
    unique, inverse = np.unique(keys, return_inverse=True)
    zmax = np.full(unique.shape[0], -np.inf, dtype=np.float64)
    np.maximum.at(zmax, inverse, pts[:, 2].astype(np.float64))
    return dict(zip(unique.tolist(), zmax.tolist()))
