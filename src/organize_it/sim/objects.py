from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sapien.core as sapien
import sapien.physx as physx

from organize_it.assets.registry import AssetHandle, AssetRegistry

NONCONVEX_CONTAINER_TAGS = {"holder"}

# Cap PhysX penetration-recovery speed on every spawned dynamic body. SAPIEN 3
# exposes no engine-wide default for this (PhysxBodyConfig only has sleep_threshold
# and solver iterations), so we apply it per body at the single spawn chokepoint --
# it takes effect globally for both generation and teleport. This is a numerical-
# stability safeguard: a degenerate collision contact (e.g. a thin coacd hull) or an
# initial interpenetration must not be able to eject an object at explosive speed.
# It bounds only HOW FAST a penetration is resolved -- the settled equilibrium and
# all non-penetrating contacts are unchanged.
MAX_DEPENETRATION_VELOCITY = 0.5

Vec3 = tuple[float, float, float]
Mat3 = tuple[Vec3, Vec3, Vec3]


@dataclass(frozen=True)
class Asset:
    handle: AssetHandle
    scale: Vec3 | None = None

    def __post_init__(self) -> None:
        if self.scale is None:
            object.__setattr__(self, "scale", tuple(float(v) for v in self.handle.record.geometry.scale))

    @property
    def id(self) -> str:
        return self.handle.asset_id

    @property
    def label(self) -> str:
        return self.handle.record.label

    @property
    def tags(self) -> tuple[str, ...]:
        return tuple(self.handle.record.semantics.tags)

    @property
    def source(self) -> str:
        return self.handle.record.source

    @property
    def stable_rotation(self) -> Mat3:
        return tuple(tuple(float(v) for v in row) for row in self.handle.record.geometry.stable_rotation)

    @property
    def visual_mesh(self) -> Path:
        return self.handle.visual_mesh_path()

    @property
    def collision_mesh(self) -> Path:
        return self.handle.collision_mesh_path()

    @property
    def collision_shape(self) -> str:
        data = json.loads(self.handle.asset_json_path.read_text())
        return str(data.get("geometry", {}).get("collision_shape") or "")

    @property
    def com_height_frac(self) -> float | None:
        """Optional per-asset override: place the center of mass this fraction of the
        object's height above its resting base (bottom-heavy). Only assets that
        declare physics.com_height_frac are affected -- meant for tall bottles."""
        data = json.loads(self.handle.asset_json_path.read_text())
        v = data.get("physics", {}).get("com_height_frac")
        return None if v is None else float(v)

    @property
    def pybullet_collision_mesh(self) -> Path:
        return self.handle.pybullet_mesh_path()


@dataclass(frozen=True)
class SceneObject:
    """A spawned asset. Poses are read/written in the asset's stable-transform frame,
    so callers never touch the raw mesh frame."""

    id: str  # scene-unique instance id
    asset: Asset
    entity: sapien.Entity
    stable: sapien.Pose  # raw mesh frame -> stable frame

    def set_pose(self, pose: sapien.Pose) -> None:
        self.entity.set_pose(pose * self.stable)

    def get_pose(self) -> sapien.Pose:
        return self.entity.get_pose() * self.stable.inv()


def _set_bottom_heavy_com(body, stable_rotation, frac: float) -> None:
    """Move the auto-computed center of mass down to `frac` of the object's height
    above its resting base (bottom-heavy, like a liquid-filled bottle). The resting
    'up' direction comes from the asset's stable_rotation, so this pushes the CoM
    straight DOWN regardless of the mesh's canonical axis. Applied only to assets
    that declare physics.com_height_frac (tall bottles)."""
    pts = []
    for sh in body.get_collision_shapes():
        try:
            verts = np.asarray(sh.get_vertices(), dtype=np.float64) * np.asarray(
                sh.get_scale(), dtype=np.float64
            )
            local = sh.get_local_pose().to_transformation_matrix()
            pts.append((local @ np.c_[verts, np.ones(len(verts))].T).T[:, :3])
        except Exception:
            pass  # non-convex-mesh shape (box/etc.): no vertices to read
    if not pts:
        return
    P = np.concatenate(pts)
    Rs = np.asarray(stable_rotation, dtype=np.float64)
    up = Rs.T @ np.array([0.0, 0.0, 1.0])  # local dir that points up when standing
    up = up / (np.linalg.norm(up) + 1e-9)
    proj = P @ up
    lo, hi = float(proj.min()), float(proj.max())
    com = P.mean(0) + (lo + frac * (hi - lo) - float(proj.mean())) * up
    body.set_cmass_local_pose(sapien.Pose(com))


def spawn(scene: sapien.Scene, asset: Asset, id: str) -> SceneObject:
    """asset.json is the only source of truth: collision from geometry.collision_mesh /
    collision_shape, mass / friction / restitution from physics. A URDF only supplies the
    visual (and its collision, while asset.json still points collision_mesh at the URDF)."""
    scale = tuple(float(v) for v in asset.scale)
    phys = asset.handle.record.physics
    material = physx.PhysxMaterial(float(phys.friction), float(phys.friction), float(phys.restitution))
    if asset.visual_mesh.suffix == ".urdf":  # urdf bakes its own visual meshes + scale
        loader = scene.create_urdf_loader()
        loader.scale = scale[0]
        loader.fix_root_link = False
        builder = loader.parse(str(asset.visual_mesh))[1][0]
        builder._auto_inertial = True  # ignore the URDF <inertial>; mass comes from asset.json below
        if asset.collision_mesh.suffix.lower() == ".urdf":
            for record in builder.collision_records:
                record.material = material
        else:  # asset.json points at a separate collision mesh: it replaces the URDF <collision>
            builder.collision_records = []
            _add_collision(builder, asset, scale, material)
        builder.set_physx_body_type("dynamic")
        entity = builder.build(name=id)
    else:
        builder = scene.create_actor_builder()
        builder.set_physx_body_type("dynamic")
        _add_collision(builder, asset, scale, material)
        builder.add_visual_from_file(filename=str(asset.visual_mesh), scale=scale)
        entity = builder.build(name=id)
    body = entity.find_component_by_type(physx.PhysxRigidDynamicComponent)
    if body is not None:
        # mass from asset.json; inertia from the collision geometry, scaled to that mass
        mass = float(phys.mass)
        inertia = np.asarray(body.inertia, dtype=np.float64) * (mass / max(float(body.mass), 1e-12))
        body.set_mass(mass)
        body.set_inertia(inertia)
        body.set_max_depenetration_velocity(MAX_DEPENETRATION_VELOCITY)
        frac = asset.com_height_frac
        if frac is not None:
            _set_bottom_heavy_com(body, asset.stable_rotation, frac)
    return SceneObject(id, asset, entity, _rotation_pose(asset.stable_rotation))


def _add_collision(builder, asset: Asset, scale, material) -> None:
    """compound_convex: every object / group in collision_mesh becomes one convex hull."""
    shape = asset.collision_shape
    if shape == "compound_convex" or (not shape and not _needs_nonconvex_collision(asset)):
        builder.add_multiple_convex_collisions_from_file(
            filename=str(asset.collision_mesh), scale=scale, material=material
        )
    elif shape == "nonconvex" or (not shape and _needs_nonconvex_collision(asset)):
        builder.add_nonconvex_collision_from_file(
            filename=str(asset.collision_mesh), scale=scale, material=material
        )
    else:
        raise ValueError(f"unsupported collision_shape for {asset.id}: {shape!r}")


def _needs_nonconvex_collision(asset: Asset) -> bool:
    tags = {tag.lower() for tag in asset.tags}
    return bool(tags & NONCONVEX_CONTAINER_TAGS)


class AssetLibrary:
    def __init__(self):
        registry = AssetRegistry.load()
        self.assets = {item.asset_id: Asset(item) for item in registry.list(enabled_only=False)}

    def __getitem__(self, asset_id: str) -> Asset:
        return self.assets[asset_id]


def _rotation_pose(rotation: Mat3) -> sapien.Pose:
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    return sapien.Pose(matrix)
