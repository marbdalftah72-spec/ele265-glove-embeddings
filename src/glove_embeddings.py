"""Utilities for exploring GloVe word embeddings.

Loads vectors in the standard GloVe text format (one word followed by its
float components per line) and provides cosine similarity, nearest
neighbours and word-analogy queries. Pure standard library.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

Vector = Tuple[float, ...]


def load_glove(path: str | Path, limit: int | None = None) -> Dict[str, Vector]:
    """Load GloVe vectors from a text file.

    Each line is ``word v1 v2 ... vd``. Lines whose component count differs
    from the first valid line are skipped, so a truncated final line cannot
    corrupt the vocabulary.
    """
    vectors: Dict[str, Vector] = {}
    dimension: int | None = None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            word, raw = parts[0], parts[1:]
            try:
                vector = tuple(float(x) for x in raw)
            except ValueError:
                continue
            if dimension is None:
                dimension = len(vector)
            elif len(vector) != dimension:
                continue
            vectors[word] = vector
            if limit is not None and len(vectors) >= limit:
                break
    return vectors


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity in [-1, 1]; 0.0 when either vector is zero."""
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimension")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def most_similar(
    vectors: Dict[str, Vector],
    word: str,
    top_n: int = 10,
    exclude: Iterable[str] = (),
) -> List[Tuple[str, float]]:
    """Return the ``top_n`` nearest neighbours of ``word`` by cosine."""
    if word not in vectors:
        raise KeyError(f"{word!r} is not in the vocabulary")
    banned = {word, *exclude}
    scored = [
        (other, cosine_similarity(vectors[word], vec))
        for other, vec in vectors.items()
        if other not in banned
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]


def analogy(
    vectors: Dict[str, Vector],
    a: str,
    b: str,
    c: str,
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """Solve ``a : b :: c : ?`` as nearest neighbours of ``b - a + c``."""
    for word in (a, b, c):
        if word not in vectors:
            raise KeyError(f"{word!r} is not in the vocabulary")
    target = tuple(
        vb - va + vc
        for va, vb, vc in zip(vectors[a], vectors[b], vectors[c])
    )
    scored = [
        (word, cosine_similarity(target, vec))
        for word, vec in vectors.items()
        if word not in {a, b, c}
    ]
    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:top_n]
