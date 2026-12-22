import importlib.util
from pathlib import Path
import unittest
import numpy as np

path = Path(__file__).resolve().parents[1] / 'analysis' / 'svd_image.py'
spec = importlib.util.spec_from_file_location('svd_image', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class SvdImageTests(unittest.TestCase):
    def test_rank_one_reconstructs_rank_one_rgb(self):
        base = np.outer([1., 2., 3.], [3., 5., 7., 9.])
        image = np.stack((base, 2 * base, -base), axis=2)
        np.testing.assert_allclose(mod.reconstruct_image(image, 1), image, atol=1e-12)

    def test_rank_and_shape_validation(self):
        for rank in (0, 4, True, 1.0):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                mod.reconstruct_image(np.zeros((3, 4, 3)), rank)
        with self.assertRaises(ValueError):
            mod.reconstruct_image(np.zeros((3, 4)), 1)
        with self.assertRaises(ValueError):
            mod.reconstruct_image(np.full((3, 4, 3), np.nan), 1)

    def test_factor_count_does_not_claim_byte_savings(self):
        self.assertAlmostEqual(mod.factor_element_ratio(3, 4, 1), 8 / 12)
        self.assertGreater(mod.factor_element_ratio(3, 4, 3), 1)
        with self.assertRaises(ValueError):
            mod.factor_element_ratio(3, 4, 5)


if __name__ == '__main__':
    unittest.main()
