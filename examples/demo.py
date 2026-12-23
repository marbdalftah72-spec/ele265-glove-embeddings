"""Demo on a tiny built-in vocabulary (no download needed).

For real vectors, download a GloVe release (e.g. glove.6B.100d.txt) and
pass its path:  python examples/demo.py path/to/glove.6B.100d.txt
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glove_embeddings import analogy, load_glove, most_similar

TOY = {
    "king": (1.0, 1.0),
    "queen": (1.0, 0.9),
    "man": (0.0, 1.0),
    "woman": (0.0, 0.9),
    "apple": (-1.0, -1.0),
    "banana": (-0.9, -1.0),
}


def main() -> None:
    vectors = load_glove(sys.argv[1]) if len(sys.argv) > 1 else TOY
    probe = "king" if "king" in vectors else next(iter(vectors))
    print(f"Nearest neighbours of {probe!r}:")
    for word, score in most_similar(vectors, probe, top_n=5):
        print(f"  {word:<15} {score:.3f}")
    if {"man", "king", "woman"} <= vectors.keys():
        print("Analogy man : king :: woman : ?")
        for word, score in analogy(vectors, "man", "king", "woman", top_n=3):
            print(f"  {word:<15} {score:.3f}")


if __name__ == "__main__":
    main()
