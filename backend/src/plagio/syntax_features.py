"""Features sintácticas: VERSIÓN DUMMY.
"""
from __future__ import annotations

import hashlib
import random

SYNTAX_KEYS = ["dep_tree_sim", "pos_seq_sim", "synonym_overlap"]


def extract_syntax_features(reference: str, input: str) -> dict[str, float]:  # noqa: A002
    # Determinista por par: el mismo par siempre da los mismos valores.
    seed = int(hashlib.md5(f"{reference}\x00{input}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return {k: rng.random() for k in SYNTAX_KEYS}
