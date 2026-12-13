from __future__ import annotations

import re
from typing import Any


_TABLE_WORDS = {"table", "tabletop", "desk"}

# Object nouns that commonly form a "table <noun>" compound naming a DISTINCT
# tabletop object rather than the table/desk surface itself (e.g. "table_lamp",
# "table_clock"). When an id carries a table word together with one of these it
# is such an object and must NOT be filtered out as the surface -- otherwise the
# table LAMP is excluded everywhere the surface is (goal matching, view render,
# goal-confine pose). object_id_words already strips trailing instance numbers,
# so "table_lamp_4" -> ["table", "lamp"].
_NON_TABLE_COMPOUND_WORDS = {
    "lamp",
    "clock",
    "fan",
    "light",
    "mirror",
    "plant",
    "vase",
    "tennis",
    "runner",
    "cloth",
    "mat",
    "tray",
    "sign",
    "calendar",
    "stand",
    "easel",
    "caddy",
    "organizer",
}


def object_id_words(obj_id: Any) -> list[str]:
    text = str(obj_id or "").strip().lower()
    if not text:
        return []
    text = re.sub(r"[_\-/]+", " ", text)
    words: list[str] = []
    for raw_word in re.findall(r"[a-z0-9]+", text):
        word = re.sub(r"\d+$", "", raw_word)
        if word:
            words.append(word)
    return words


def is_table_object_id(obj_id: Any) -> bool:
    """True only for the actual table/desk *surface* id.

    False for:
      * single-word compounds like "tableware" (object_id_words keeps it whole,
        so it never matches a table word);
      * "table <object>" compounds naming a distinct tabletop object such as
        "table_lamp" / "table_clock" -- guarded by _NON_TABLE_COMPOUND_WORDS so
        the table lamp is not filtered out as the surface.
    """
    words = object_id_words(obj_id)
    if not words:
        return False
    if not any(word in _TABLE_WORDS for word in words):
        return False
    if any(word in _NON_TABLE_COMPOUND_WORDS for word in words):
        return False
    return True
