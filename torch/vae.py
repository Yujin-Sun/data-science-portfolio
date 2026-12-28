"""VAE model and loss extracted from an educational notebook.

No dataset, training, or download is initiated by importing this module.
"""
import torch
from torch import nn
from torch.nn import functional as F


class VAE(nn.Module):

    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1), nn.ReLU(), nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1), nn.ReLU(), nn.Flatten())
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)
        self.decoder_input = nn.Linear(latent_dim, 64 * 7 * 7)
        self.decoder = nn.Sequential(nn.Unflatten(1, (64, 7, 7)), nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1), nn.ReLU(), nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1), nn.Sigmoid())

    def encode(self, images):
        features = self.encoder(images)
        return (self.fc_mu(features), self.fc_logvar(features))

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        return mu + std * noise

    def decode(self, latent):
        features = self.decoder_input(latent)
        return self.decoder(features)

    def forward(self, images):
        mu, logvar = self.encode(images)
        latent = self.reparameterize(mu, logvar)
        return (self.decode(latent), mu, logvar)


def compute_vae_loss(reconstructed, images, mu, logvar):
    batch_size = images.size(0)
    reconstruction_loss = F.binary_cross_entropy(reconstructed, images, reduction='sum') / batch_size
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = reconstruction_loss + kl_loss
    return (total_loss, reconstruction_loss, kl_loss)
