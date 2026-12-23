<div align="center">

<img src="assets/logo.svg" alt="GloVe Embeddings logo" width="180" />

# ELE 265 — GloVe Word Embeddings

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

Exploring GloVe word vectors: loading, cosine similarity,
nearest neighbours and word analogies.

</div>

## Overview

GloVe (Global Vectors for Word Representation) represents each word as a
dense vector learned from global co-occurrence statistics, so words used
in similar contexts sit close together in the vector space. This project
implements the core exploration operations on top of those vectors:

| Operation | What it answers |
|---|---|
| ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat&logo=python&logoColor=white) Cosine similarity | How close are two words in meaning? |
| ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat&logo=python&logoColor=white) Nearest neighbours | Which words are most similar to a probe word? |
| ![Python](https://img.shields.io/badge/-Python-3776AB?style=flat&logo=python&logoColor=white) Analogy | `king − man + woman ≈ ?` |

## Repository layout

- `src/glove_embeddings.py` — GloVe text-format loader, cosine
  similarity, `most_similar` and `analogy`. Pure standard library.
- `tests/test_glove_embeddings.py` — unit tests (synthetic vocabulary,
  malformed-line handling, analogy check).
- `examples/demo.py` — runnable demo on a toy vocabulary, or on a real
  GloVe file passed as an argument.
- `docs/method.md` — method notes: what GloVe is and how the geometry
  is used.
- `assets/logo.svg` — project logo.

## Quick start

```bash
python examples/demo.py
python -m unittest discover -s tests -v
```

With real vectors (for example `glove.6B.100d.txt` from the Stanford NLP
GloVe page):

```bash
python examples/demo.py path/to/glove.6B.100d.txt
```

## Author

Ammar Abdel Fattah — AI Engineer.
GitHub: https://github.com/marbdalftah72-spec
LinkedIn: https://www.linkedin.com/in/ammar-abdelfattah-ai/
