from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from organize_it.config import DATASET_ROOT

from .schemas import CATALOG_SCHEMA_VERSION, AssetRecord


def default_catalog_path() -> Path:
    return DATASET_ROOT / "asset_library" / "catalog.json"


def default_assets_index_path(catalog_path: Path) -> Path:
    return catalog_path.parent / "assets.json"


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_source_root(root_text: str, *, library_root: Path) -> Path:
    root = Path(str(root_text)).expanduser()
    if root.is_absolute():
        return root.resolve()
    return (library_root / root).resolve()


def _resolve_path(
    path_ref: Any, *, asset_dir: Path, library_root: Path, source: str, source_roots: Mapping[str, Path]
) -> Path:
    if not isinstance(path_ref, Mapping):
        raise ValueError(f"asset_v2 path reference must be an object, got: {path_ref!r}")
    base = str(path_ref["base"])
    path = Path(str(path_ref["path"])).expanduser()
    if base == "absolute":
        return path.resolve()
    if base == "asset_dir":
        return (asset_dir / path).resolve()
    if base == "source_root":
        return (source_roots[str(source)] / path).resolve()
    raise ValueError(f"Unsupported asset path base: {base!r}")


def _overwrite_asset_json_path(overwrite_dir: Path, asset_id: str, asset_json_path: Path) -> Path:
    if "/" in asset_id:
        raise ValueError(f"asset_id cannot be used as an overwrite filename: {asset_id}")
    path = overwrite_dir / f"{asset_id}.json"
    return path if path.is_file() else asset_json_path


@dataclass(frozen=True)
class AssetHandle:
    record: AssetRecord
    asset_dir: Path
    library_root: Path
    asset_json_path: Path
    source_roots: Mapping[str, Path] = None  # type: ignore[assignment]

    @property
    def asset_id(self) -> str:
        return self.record.asset_id

    def resolve_path(self, path_ref: Any) -> Path:
        if not path_ref:
            raise ValueError(f"Empty path for asset {self.asset_id}")
        return _resolve_path(
            path_ref,
            asset_dir=self.asset_dir,
            library_root=self.library_root,
            source=self.record.source,
            source_roots=self.source_roots or {},
        )

    def visual_mesh_path(self) -> Path:
        return self.resolve_path(self.record.geometry.visual_mesh)

    def collision_mesh_path(self) -> Path:
        path = self.record.geometry.collision_mesh or self.record.geometry.visual_mesh
        return self.resolve_path(path)

    def pybullet_mesh_path(self) -> Path:
        path = (
            self.record.geometry.pybullet_collision_mesh
            or self.record.geometry.collision_mesh
            or self.record.geometry.visual_mesh
        )
        return self.resolve_path(path)

    def curobo_mesh_path(self) -> Path:
        path = self.record.geometry.pybullet_collision_mesh or self.record.geometry.collision_mesh
        return self.resolve_path(path)


class AssetRegistry:
    def __init__(self, handles: Iterable[AssetHandle], *, catalog_path: Path | None = None) -> None:
        self.catalog_path = catalog_path
        self._handles = {handle.asset_id: handle for handle in handles}

    @classmethod
    def load(
        cls,
        catalog_path: str | Path | None = None,
        *,
        asset_json_overwrite_dir: str | Path | None = None,
    ) -> "AssetRegistry":
        path = Path(catalog_path) if catalog_path is not None else default_catalog_path()
        path = path.expanduser().resolve()
        data = _read_json(path)
        if not isinstance(data, dict):
            raise ValueError(f"Asset catalog must be a JSON object: {path}")
        version = str(data.get("schema_version", ""))
        if version != CATALOG_SCHEMA_VERSION:
            raise ValueError(f"Unsupported asset catalog schema {version!r}: {path}")

        library_root = path.parent.resolve()

        source_roots = {
            str(key): _resolve_source_root(str(value), library_root=library_root)
            for key, value in dict(data["source_roots"]).items()
        }
        overwrite_dir = (
            Path(asset_json_overwrite_dir).expanduser().resolve()
            if asset_json_overwrite_dir is not None
            else None
        )
        if overwrite_dir is not None and not overwrite_dir.is_dir():
            raise ValueError(f"Asset json overwrite dir does not exist: {overwrite_dir}")

        assets_data = _read_json(default_assets_index_path(path))
        if not isinstance(assets_data, dict) or not isinstance(assets_data.get("assets"), list):
            raise ValueError(
                f"Asset index must be a JSON object with an assets list: {default_assets_index_path(path)}"
            )

        handles: list[AssetHandle] = []
        for item in assets_data["assets"]:
            if not isinstance(item, dict) or "asset_id" not in item or "asset_json" not in item:
                raise ValueError(f"assets.json entries must contain asset_id and asset_json: {item!r}")
            asset_id = str(item["asset_id"])
            asset_json_path = Path(str(item["asset_json"])).expanduser()
            if not asset_json_path.is_absolute():
                asset_json_path = (library_root / asset_json_path).resolve()
            asset_dir = asset_json_path.parent
            record_path = (
                _overwrite_asset_json_path(overwrite_dir, asset_id, asset_json_path)
                if overwrite_dir is not None
                else asset_json_path
            )
            record_data = _read_json(record_path)
            record = AssetRecord.from_dict(record_data)
            if record.asset_id != asset_id:
                raise ValueError(f"Asset id mismatch in {record_path}: {record.asset_id!r} vs {asset_id!r}")
            handles.append(
                AssetHandle(
                    record=record,
                    asset_dir=asset_dir,
                    library_root=library_root,
                    asset_json_path=record_path,
                    source_roots=source_roots,
                )
            )
        return cls(handles, catalog_path=path)

    def get(self, asset_id: str) -> AssetHandle:
        try:
            return self._handles[str(asset_id)]
        except KeyError as exc:
            raise KeyError(f"Unknown asset_id {asset_id!r}. Available: {len(self._handles)} assets") from exc

    def ids(self, *, enabled_only: bool = True) -> list[str]:
        return [
            asset_id
            for asset_id, handle in sorted(self._handles.items())
            if (handle.record.semantics.enabled or not enabled_only)
        ]

    def list(self, *, category: str | None = None, enabled_only: bool = True) -> list[AssetHandle]:
        out: list[AssetHandle] = []
        category_l = category.lower() if category is not None else None
        for handle in self._handles.values():
            sem = handle.record.semantics
            if enabled_only and not sem.enabled:
                continue
            if category_l is not None and sem.category.lower() != category_l:
                continue
            out.append(handle)
        return sorted(out, key=lambda handle: handle.asset_id)

    def __len__(self) -> int:
        return len(self._handles)

    def __contains__(self, asset_id: object) -> bool:
        return str(asset_id) in self._handles
