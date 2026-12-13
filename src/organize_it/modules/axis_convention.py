"""Explicit world <-> DSL axis convention (the layout DSL's own coordinate domain).

The layout DSL is authored in an image-anchored frame: ``+x`` = image right,
``+y`` = image far (away from the viewer), per the DSL guide. Historically every
interpreter SILENTLY assumed the world frame matched this exactly -- i.e. world
axis 0 == DSL ``+x`` and world axis 1 == DSL ``+y``. That holds only in
simulation. On the real robot the world is the UR5 base frame, rotated 180 deg
about z, so DSL ``+x`` = world ``-x`` and DSL ``+y`` = world ``-y``.

**The rule this module exists to make explicit:** the DSL is its own coordinate
domain. Anything raw that arrives from perception (in the world/UR5 frame) must
be converted *into* the DSL domain before any DSL reasoning touches it, and any
DSL-domain result must be converted *back* to world before it is applied to world
geometry. This holds for every quantity without exception -- absolute positions
included. An offset between two perceived objects is computed by converting BOTH
endpoints into the DSL domain and subtracting there, never by flipping a
world-frame delta, even though the two are numerically equal.

Inside the DSL domain no conversion appears: relations compose in DSL
coordinates. The conversion is visible only at the domain boundary, which is
exactly where it belongs.

The convention is a per-axis sign, resolved from the scene's
``tabletop_area.json`` ``frame`` tag (real UR5 scenes are tagged ``ur5_base``;
sim scenes use a table-centered frame and get the identity convention).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DslAxisConvention:
    """World-frame sign of each DSL axis direction (``+1`` aligned, ``-1`` flipped).

    ``z`` is never flipped: both frames share gravity-up.
    """

    x: int = 1
    y: int = 1

    # -- scalars ------------------------------------------------------------
    def sign(self, axis: str) -> int:
        """World sign of DSL axis ``"x"`` / ``"y"`` (``+1`` or ``-1``)."""
        key = str(axis).lower()
        if key == "x":
            return int(self.x)
        if key == "y":
            return int(self.y)
        raise ValueError(f"axis must be 'x' or 'y', got {axis!r}")

    def world_to_dsl_scalar(self, value: float, axis: str) -> float:
        """Bring one world-frame axis coordinate INTO the DSL domain."""
        return float(value) * self.sign(axis)

    def dsl_to_world_scalar(self, value: float, axis: str) -> float:
        """Take one DSL-domain axis coordinate BACK to the world frame."""
        return float(value) * self.sign(axis)

    # -- points -------------------------------------------------------------
    def world_to_dsl_point(self, point: Any) -> np.ndarray:
        """Bring an ``(x, y[, z])`` world point INTO the DSL domain (z untouched)."""
        return self._flip_point(point)

    def dsl_to_world_point(self, point: Any) -> np.ndarray:
        """Take an ``(x, y[, z])`` DSL-domain point BACK to the world frame."""
        return self._flip_point(point)

    def _flip_point(self, point: Any) -> np.ndarray:
        arr = np.array(point, dtype=np.float64, copy=True)
        if arr.shape[-1] < 2:
            raise ValueError(f"point must have at least x,y; got shape {arr.shape}")
        arr[..., 0] *= self.x
        arr[..., 1] *= self.y
        return arr

    # -- rigid transforms ---------------------------------------------------
    def matrix(self) -> np.ndarray:
        """The 4x4 flip itself (involutive: it is its own inverse)."""
        return np.diag([float(self.x), float(self.y), 1.0, 1.0])

    def dsl_to_world_transform(self, T: Any) -> np.ndarray:
        """Re-express a DSL-domain 4x4 delta in the world frame (conjugation).

        Flips the x/y translation and leaves a z-axis (yaw) rotation's angle
        unchanged, which is what a 180 deg about-z frame change does.
        """
        F = self.matrix()
        return F @ np.asarray(T, dtype=np.float64) @ np.linalg.inv(F)

    def world_to_dsl_transform(self, T: Any) -> np.ndarray:
        """Re-express a world-frame 4x4 delta in the DSL domain (conjugation)."""
        F = self.matrix()
        return np.linalg.inv(F) @ np.asarray(T, dtype=np.float64) @ F


# DSL domain == world frame (simulation / table-centered scenes).
SIM_CONVENTION = DslAxisConvention(1, 1)
# Real UR5 base frame: 180 deg about z, so both x and y are flipped.
UR5_CONVENTION = DslAxisConvention(-1, -1)

# tabletop_area.json "frame" tag that marks the real UR5-base world frame.
UR5_BASE_FRAME = "ur5_base"


def convention_for_frame(frame: str | None) -> DslAxisConvention:
    """Map a ``tabletop_area.json`` ``frame`` tag to its axis convention."""
    return UR5_CONVENTION if frame == UR5_BASE_FRAME else SIM_CONVENTION


def convention_from_folder(folder: str | Path | None) -> DslAxisConvention:
    """Read the scene's axis convention from ``<folder>/tabletop_area.json``.

    Falls back to :data:`SIM_CONVENTION` when the file or its ``frame`` tag is
    missing -- exactly the sim / legacy case.
    """
    if folder is None:
        return SIM_CONVENTION
    path = Path(folder) / "tabletop_area.json"
    if not path.is_file():
        return SIM_CONVENTION
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return SIM_CONVENTION
    frame = data.get("frame")
    return convention_for_frame(str(frame) if frame is not None else None)
