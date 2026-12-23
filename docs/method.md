# Method Notes — GloVe Embeddings

## What GloVe is

GloVe (Global Vectors for Word Representation, Pennington, Socher &
Manning, 2014) learns a dense vector per word from global word–word
co-occurrence statistics of a corpus. Words used in similar contexts end
up close in the vector space, which makes geometric operations meaningful:

- **Similarity** — cosine similarity between two vectors.
- **Nearest neighbours** — the words with the highest cosine to a probe.
- **Analogy** — `b - a + c` lands near the word that completes
  `a : b :: c : ?` (the classic example: king − man + woman ≈ queen).

## What this repository contains

- `src/glove_embeddings.py` — loader for the standard GloVe text format,
  cosine similarity, nearest neighbours and analogy search. Pure Python
  standard library, no third-party dependencies.
- `tests/test_glove_embeddings.py` — unit tests on a small synthetic
  vocabulary, including malformed-line handling in the loader.
- `examples/demo.py` — runnable demo; works on a built-in toy vocabulary
  and accepts a real GloVe file path as an argument.

## Using real vectors

Download a GloVe release (for example `glove.6B.100d.txt` from the
Stanford NLP GloVe page), then:

```bash
python examples/demo.py path/to/glove.6B.100d.txt
```

The loader can cap memory with `load_glove(path, limit=N)` to read only
the first N (most frequent) words.
