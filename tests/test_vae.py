import importlib.util
from pathlib import Path
import unittest
import torch

path = Path(__file__).resolve().parents[1] / 'torch' / 'vae.py'
spec = importlib.util.spec_from_file_location('portfolio_vae', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class VaeTests(unittest.TestCase):
    def test_shapes_losses_and_gradients(self):
        torch.manual_seed(4)
        model = module.VAE(latent_dim=4)
        images = torch.rand(2, 1, 28, 28)
        reconstruction, mu, logvar = model(images)
        self.assertEqual(reconstruction.shape, images.shape)
        self.assertEqual(mu.shape, (2, 4))
        self.assertEqual(logvar.shape, (2, 4))
        total, reconstruction_loss, kl = module.compute_vae_loss(reconstruction, images, mu, logvar)
        self.assertTrue(torch.isfinite(total))
        self.assertTrue(torch.allclose(total, reconstruction_loss + kl))
        total.backward()
        self.assertTrue(torch.isfinite(model.fc_mu.weight.grad).all())

    def test_unit_gaussian_has_zero_kl(self):
        image = torch.full((1, 1, 28, 28), 0.5)
        zeros = torch.zeros(1, 4)
        _, _, kl = module.compute_vae_loss(image, image, zeros, zeros)
        self.assertEqual(kl.item(), 0.0)


if __name__ == '__main__':
    unittest.main()
