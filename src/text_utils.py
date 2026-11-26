"""
src/text_utils.py
=================
Text helpers shared by RAID and Hacker News processing.

IMPORTANT: RAID texts and Hacker News comments must be cleaned with the SAME
clean_text() function, so the detector sees the same kind of text in training
and in measurement.
"""

import hashlib
import unicodedata

import pandas as pd

_INVISIBLE_CHARS = ("​", "‌", "‍", "﻿")


def clean_text(s) -> str:
    """Normalize a text.
    - Unicode normalization (NFKC): maps look-alike characters to one canonical form.
    - Removes invisible characters (zero-width spaces, BOM).
    - Collapses all whitespace / line breaks into single spaces.
    """
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    s = unicodedata.normalize("NFKC", str(s))
    for ch in _INVISIBLE_CHARS:
        s = s.replace(ch, "")
    return " ".join(s.split())


def word_count(s: str) -> int:
    """Number of whitespace-separated words."""
    return len(s.split()) if s else 0


def stable_hash(value) -> int:
    """Deterministic hash: the same value always maps to the same number, on every run and machine."""
    return int(hashlib.md5(str(value).encode("utf-8")).hexdigest(), 16)
