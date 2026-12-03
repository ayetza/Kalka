"""Features sintácticas. VERSIÓN DUMMY: números aleatorios, siempre iguales para el mismo par.

El reemplazo real debe conservar la firma y estas llaves:
    extract_syntax_features(reference, input) -> dict[str, float]
    SYNTAX_KEYS = ["dep_tree_sim", "pos_seq_sim", "synonym_overlap"]
"""
from __future__ import annotations

import hashlib
import random

SYNTAX_KEYS = ["dep_tree_sim", "pos_seq_sim", "synonym_overlap"]


def extract_syntax_features(reference: str, input: str) -> dict[str, float]:  # noqa: A002
    """Dummy: un float en [0, 1] por cada llave de `SYNTAX_KEYS`."""
    seed = int(hashlib.md5(f"{reference}\x00{input}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    return {k: rng.random() for k in SYNTAX_KEYS}
