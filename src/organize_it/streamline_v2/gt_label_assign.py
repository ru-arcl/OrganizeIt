"""Assign readable object ids for streamline v2 GT segmentation."""

from __future__ import annotations

import re
from typing import Any


GT_LABEL_KEYWORDS = (
    "coffee_mug",
    "mug",
    "plate",
    "cup",
    "fork",
    "knife",
    "spoon",
)


def assign_gt_object_ids(
    rows: list[dict[str, Any]],
    keywords: tuple[str, ...] = GT_LABEL_KEYWORDS,
    *,
    messy: dict[str, Any] | None = None,
) -> dict[int, dict[str, Any]]:
    """Map GT instance ids to readable v2 object ids.

    When messy metadata is available, ``item_id=obj:N`` maps through
    ``items[N-1].slot`` to ``manifest.role``. Without it, retain the legacy
    item/class keyword assignment.
    """
    if messy is not None:
        return _assign_role_object_ids(rows, messy)

    normalized_keywords = tuple(str(keyword).strip().lower() for keyword in keywords)
    if len(set(normalized_keywords)) != len(normalized_keywords):
        raise ValueError("GT label keywords must be unique")

    rows_by_instance: dict[int, dict[str, Any]] = {}
    keyword_groups: dict[str, list[int]] = {}
    output: dict[int, dict[str, Any]] = {}

    for row in rows:
        instance_id = int(row["instance_id"])
        if instance_id in rows_by_instance:
            raise ValueError(f"duplicate GT instance_id: {instance_id}")
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"GT row {instance_id} missing metadata")
        default_object_id, default_source = _default_object_id(metadata, instance_id)

        keyword = _best_keyword_match(metadata, normalized_keywords) if default_source == "item_id" else None
        rows_by_instance[instance_id] = row
        output[instance_id] = {
            "default_object_id": default_object_id,
            "matched_keyword": keyword,
            "object_id": default_object_id,
        }
        if keyword is not None:
            keyword_groups.setdefault(keyword, []).append(instance_id)

    for keyword, instance_ids in keyword_groups.items():
        ordered = sorted(instance_ids)
        if len(ordered) == 1:
            output[ordered[0]]["object_id"] = keyword
            continue
        for index, instance_id in enumerate(ordered, start=1):
            output[instance_id]["object_id"] = f"{keyword}_{index}"

    object_ids = [str(row["object_id"]) for row in output.values()]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError(f"assigned GT object ids must be unique: {object_ids}")
    return output


def _assign_role_object_ids(
    rows: list[dict[str, Any]],
    messy: dict[str, Any],
) -> dict[int, dict[str, Any]]:
    items = messy.get("items")
    manifest = messy.get("manifest")
    if not isinstance(items, list) or not isinstance(manifest, list):
        raise ValueError("messy.json must contain list fields: items and manifest")

    roles_by_slot: dict[str, str] = {}
    for entry in manifest:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid messy manifest entry: {entry!r}")
        slot = entry.get("slot")
        role = entry.get("role")
        if not isinstance(slot, str) or not slot.strip():
            raise ValueError(f"messy manifest entry missing slot: {entry!r}")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messy manifest slot {slot!r} missing role")
        slot = slot.strip()
        if slot in roles_by_slot:
            raise ValueError(f"duplicate messy manifest slot: {slot}")
        roles_by_slot[slot] = role.strip()

    role_groups: dict[str, list[tuple[int, int]]] = {}
    output: dict[int, dict[str, Any]] = {}
    for row in rows:
        instance_id = int(row["instance_id"])
        if instance_id in output:
            raise ValueError(f"duplicate GT instance_id: {instance_id}")
        metadata = row.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError(f"GT row {instance_id} missing metadata")
        match = re.fullmatch(r"obj:(\d+)", str(metadata.get("item_id") or ""))
        if match is None:
            raise ValueError(f"GT row {instance_id} has invalid metadata.item_id")
        item_index = int(match.group(1)) - 1
        if item_index < 0 or item_index >= len(items):
            raise ValueError(f"GT row {instance_id} item_id is outside messy.items")
        item = items[item_index]
        if not isinstance(item, dict):
            raise ValueError(f"invalid messy item at index {item_index}: {item!r}")
        slot = item.get("slot")
        if not isinstance(slot, str) or slot not in roles_by_slot:
            raise ValueError(f"messy item at index {item_index} has unknown slot: {slot!r}")
        role = roles_by_slot[slot]
        output[instance_id] = {
            "default_object_id": role,
            "matched_keyword": None,
            "object_id": role,
        }
        role_groups.setdefault(role, []).append((item_index, instance_id))

    for role, indexed_instances in role_groups.items():
        ordered = [instance_id for _, instance_id in sorted(indexed_instances)]
        if len(ordered) == 1:
            continue
        for index, instance_id in enumerate(ordered, start=1):
            output[instance_id]["object_id"] = f"{role}_{index}"

    object_ids = [str(row["object_id"]) for row in output.values()]
    if len(set(object_ids)) != len(object_ids):
        raise ValueError(f"assigned GT object ids must be unique: {object_ids}")
    return output


def _default_object_id(metadata: dict[str, Any], instance_id: int) -> tuple[str, str]:
    item_id = metadata.get("item_id")
    if isinstance(item_id, str) and item_id.strip():
        return item_id.strip(), "item_id"
    cls = metadata.get("class")
    if isinstance(cls, str) and cls.strip():
        return cls.strip(), "class"
    raise ValueError(f"GT row {instance_id} missing metadata.item_id and metadata.class")


def _best_keyword_match(metadata: dict[str, Any], keywords: tuple[str, ...]) -> str | None:
    raw = " ".join(str(metadata.get(field) or "").lower() for field in ("class", "name", "asset_id"))
    normalized = re.sub(r"[^a-z0-9]+", "_", raw)
    text = f"{raw} {normalized}"
    matches = [keyword for keyword in keywords if keyword in text]
    if not matches:
        return None
    return sorted(matches, key=lambda keyword: (len(keyword), keyword))[-1]
