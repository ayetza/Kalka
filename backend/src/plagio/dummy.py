"""Datos dummy.

Genera oraciones cortas tipo SNLI. Las copias (label=1) son paráfrasis
(sinónimos, reordenamiento, oración simplificada); las no copias (label=0)
mezclan oraciones distintas y negativos difíciles (mismo sujeto, otra acción).
Solo sirve para probar que el pipeline corre de punta a punta: los números
que salen con estos datos NO significan nada.
"""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SUBJECTS = [
    ("A man", ["A guy", "A male", "Some man"]),
    ("A woman", ["A lady", "A female", "Some woman"]),
    ("A child", ["A kid", "A young child", "A little one"]),
    ("A dog", ["A puppy", "A small dog", "A pet dog"]),
    ("A teenager", ["A teen", "A young person", "An adolescent"]),
    ("A boy", ["A young boy", "A kid", "A male child"]),
    ("A girl", ["A young girl", "A kid", "A female child"]),
    ("An old man", ["An elderly man", "A senior man", "An aged man"]),
]
ACTIONS = [
    ("is riding a bike", ["is cycling", "rides a bicycle", "is on a bicycle"]),
    ("is playing soccer", ["plays football", "is kicking a ball", "is playing a ball game"]),
    ("is eating lunch", ["is having a meal", "eats food", "is having lunch"]),
    ("is jumping on a skateboard", ["is skateboarding", "does a skateboard trick", "rides a skateboard"]),
    ("is reading a book", ["reads a novel", "is looking at a book", "is reading"]),
    ("is swimming", ["is in the water", "swims", "is taking a swim"]),
    ("is sleeping", ["is asleep", "takes a nap", "is resting"]),
    ("is cooking dinner", ["prepares a meal", "is making food", "cooks"]),
]
PLACES = [
    ("in the park", ["at the park", "outdoors in a park", "in a green park"]),
    ("on a red bridge", ["on a bridge", "over a red bridge", "on top of a bridge"]),
    ("near the beach", ["by the ocean", "close to the beach", "at the shore"]),
    ("in the kitchen", ["inside the kitchen", "at home in the kitchen", "in a kitchen"]),
    ("on the street", ["outside on a road", "in the street", "on a city street"]),
    ("at school", ["in a school", "inside the school", "at the classroom"]),
]


def _sentence(rng: random.Random) -> tuple[int, int, int]:
    return rng.randrange(len(SUBJECTS)), rng.randrange(len(ACTIONS)), rng.randrange(len(PLACES))


def _render(s: int, a: int, p: int) -> str:
    return f"{SUBJECTS[s][0]} {ACTIONS[a][0]} {PLACES[p][0]}."


def _paraphrase(s: int, a: int, p: int, rng: random.Random) -> str:
    subj = rng.choice(SUBJECTS[s][1]) if rng.random() < 0.7 else SUBJECTS[s][0]
    act = rng.choice(ACTIONS[a][1]) if rng.random() < 0.7 else ACTIONS[a][0]
    place = rng.choice(PLACES[p][1]) if rng.random() < 0.6 else PLACES[p][0]
    style = rng.random()
    if style < 0.25:
        return f"{subj} {act}."
    if style < 0.5:
        return f"{place[0].upper()}{place[1:]}, {subj.lower()} {act}."
    return f"{subj} {act} {place}."


def _negative(s: int, a: int, p: int, rng: random.Random) -> str:
    if rng.random() < 0.5:
        a2 = rng.choice([i for i in range(len(ACTIONS)) if i != a])
        return f"{SUBJECTS[s][0]} {ACTIONS[a2][0]} {PLACES[p][0]}."
    s2, a2, p2 = _sentence(rng)
    while (s2, a2) == (s, a):
        s2, a2, p2 = _sentence(rng)
    return _render(s2, a2, p2)


def make_dummy(n_pairs: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Pares mitad copia y mitad no copia. Invierte el 5 % de las etiquetas."""
    rng = random.Random(seed)
    rows = []
    for i in range(n_pairs):
        s, a, p = _sentence(rng)
        ref = _render(s, a, p)
        if rng.random() < 0.5:
            rows.append((i, ref, _paraphrase(s, a, p, rng), 1))
        else:
            rows.append((i, ref, _negative(s, a, p, rng), 0))
    df = pd.DataFrame(rows, columns=["id", "reference", "input", "label"])
    # 5 % de ruido en etiquetas para que no sea trivial
    flip = df.sample(frac=0.05, random_state=seed).index
    df.loc[flip, "label"] = 1 - df.loc[flip, "label"]
    return df


def split_like_sergio(df: pd.DataFrame, seed: int = 42) -> dict[str, pd.DataFrame]:
    """80/20 estratificado y, del 80 %, un 10 % para validación (lo acordado)."""
    train_full, test = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=seed)
    train, val = train_test_split(train_full, test_size=0.1, stratify=train_full["label"], random_state=seed)
    return {"train": train, "val": val, "test": test}


def write_dummy(out_dir: str | Path, n_pairs: int = 3000, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Genera los pares, los parte y escribe `train.csv`, `val.csv` y `test.csv`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits = split_like_sergio(make_dummy(n_pairs, seed), seed)
    for name, df in splits.items():
        df.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    return splits
