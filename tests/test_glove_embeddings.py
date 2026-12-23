import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from glove_embeddings import analogy, cosine_similarity, load_glove, most_similar

VECTORS = {
    "king": (1.0, 1.0),
    "queen": (1.0, 0.9),
    "man": (0.0, 1.0),
    "woman": (0.0, 0.9),
    "apple": (-1.0, -1.0),
}


class TestGloveEmbeddings(unittest.TestCase):
    def test_cosine_identical_and_opposite(self):
        self.assertAlmostEqual(cosine_similarity((1, 0), (1, 0)), 1.0)
        self.assertAlmostEqual(cosine_similarity((1, 0), (-1, 0)), -1.0)
        self.assertEqual(cosine_similarity((0, 0), (1, 0)), 0.0)

    def test_cosine_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity((1, 0), (1, 0, 0))

    def test_most_similar_ranks_queen_first_for_king(self):
        neighbours = most_similar(VECTORS, "king", top_n=2)
        self.assertEqual(neighbours[0][0], "queen")
        self.assertNotIn("king", [w for w, _ in neighbours])

    def test_most_similar_unknown_word(self):
        with self.assertRaises(KeyError):
            most_similar(VECTORS, "missing")

    def test_analogy_king_man_woman(self):
        result = analogy(VECTORS, "man", "king", "woman", top_n=1)
        self.assertEqual(result[0][0], "queen")

    def test_load_glove_skips_bad_lines_and_respects_limit(self):
        content = "cat 1.0 0.0\ndog 0.9 0.1\nbroken x y\nshort 1.0\nbird 0.0 1.0\n"
        with tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(content)
            path = handle.name
        vectors = load_glove(path)
        self.assertEqual(sorted(vectors), ["bird", "cat", "dog"])
        self.assertEqual(len(load_glove(path, limit=2)), 2)


if __name__ == "__main__":
    unittest.main()
