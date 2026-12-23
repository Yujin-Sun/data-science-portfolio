import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1] / 'analysis' / 'embedding_ranking.py'
spec = importlib.util.spec_from_file_location('embedding_ranking', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class EmbeddingRankingTests(unittest.TestCase):
    def test_ranking_scale_invariance_and_ties(self):
        result = module.cosine_rank([2, 0], [[0, 1], [3, 0], [1, 0], [-1, 0]], k=3)
        self.assertEqual([i for i, _ in result], [1, 2, 0])
        np.testing.assert_allclose([s for _, s in result], [1, 1, 0])

    def test_rejects_invalid_embeddings_and_k(self):
        with self.assertRaises(ValueError): module.cosine_rank([0, 0], [[1, 0]], 1)
        with self.assertRaises(ValueError): module.cosine_rank([1, 0], [[0, 0]], 1)
        with self.assertRaises(ValueError): module.cosine_rank([1, 0], [[float('nan'), 1]], 1)
        with self.assertRaises(ValueError): module.cosine_rank([1, 0], [[1, 0, 0]], 1)
        with self.assertRaises(ValueError): module.cosine_rank([1, 0], [[1, 0]], 2)


if __name__ == '__main__':
    unittest.main()
