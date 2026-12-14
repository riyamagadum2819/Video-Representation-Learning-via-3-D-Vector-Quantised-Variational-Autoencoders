"""BAIR-VQVAE-Strong: temporally lossless 3-D VQ-VAE.

Layer names and shapes match the released checkpoint (results/best_model.pt), which loads with
strict=True. The original source file that defined this class was not in the project archive, so
this module is re-implemented from the paper (Eqs. 1-10) and the checkpoint's tensor shapes.

Open question: the checkpoint cannot reveal the temporal padding of the two k=4 encoder convs.
`temporal_pad="same"` (asymmetric 1+2, default) keeps 30 latent frames, as the paper states.
`temporal_pad="symmetric"` (padding=1) gives 28 latent frames but still reconstructs 30.
Check which one reproduces 34.29 dB with `evaluate.py --temporal-pad ...`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    def __init__(self, ch=128):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(ch, ch, 3, padding=1), nn.BatchNorm3d(ch), nn.ReLU(), nn.Conv3d(ch, ch, 1))

    def forward(self, x):
        return x + self.block(x)


class VectorQuantizer(nn.Module):
    """Nearest-neighbour VQ (Eq. 1), loss (Eq. 5), EMA usage (Eq. 6), dead-code reset (Eq. 7)."""

    def __init__(self, K=1024, d=128, beta=0.25, gamma=0.99, tau=0.01, sigma_r=0.01):
        super().__init__()
        self.K, self.d, self.beta, self.gamma, self.tau, self.sigma_r = K, d, beta, gamma, tau, sigma_r
        self._embedding = nn.Embedding(K, d)
        self._embedding.weight.data.uniform_(-1 / K, 1 / K)
        self.register_buffer("_usage", torch.ones(K))

    def forward(self, z):  # z: (B, d, T, H, W)
        B, d, T, H, W = z.shape
        flat = z.permute(0, 2, 3, 4, 1).reshape(-1, d)
        w = self._embedding.weight
        idx = (flat.pow(2).sum(1, keepdim=True) - 2 * flat @ w.t() + w.pow(2).sum(1)).argmin(1)
        zq = self._embedding(idx).view(B, T, H, W, d).permute(0, 4, 1, 2, 3)
        loss = F.mse_loss(zq, z.detach()) + self.beta * F.mse_loss(zq.detach(), z)
        zq = z + (zq - z).detach()  # straight-through estimator
        counts = torch.bincount(idx, minlength=self.K).float()
        if self.training:
            with torch.no_grad():
                self._usage.mul_(self.gamma).add_((1 - self.gamma) * counts)
        p = counts / counts.sum()
        perplexity = torch.exp(-(p * torch.log(p + 1e-10)).sum())
        return zq, loss, idx.view(B, T, H, W), perplexity

    @torch.no_grad()
    def reset_dead_codes(self):
        dead = self._usage < self.tau
        n = int(dead.sum())
        if n:
            self._embedding.weight.data[dead] = torch.randn(n, self.d, device=dead.device) * self.sigma_r
            self._usage[dead] = 1.0
        return n


def _enc_conv(cin, cout, temporal_pad):
    conv = nn.Conv3d(cin, cout, 4, (1, 2, 2), padding=(0 if temporal_pad == "same" else 1, 1, 1))
    return nn.Sequential(conv, nn.BatchNorm3d(cout), nn.ReLU())


class BAIRVQVAEStrong(nn.Module):
    def __init__(self, K=1024, d=128, beta=0.25, temporal_pad="same"):
        super().__init__()
        assert temporal_pad in ("same", "symmetric")
        self.temporal_pad = temporal_pad
        s = (1, 2, 2)
        self.enc1 = _enc_conv(3, 64, temporal_pad)
        self.enc2 = _enc_conv(64, d, temporal_pad)
        self.res1 = ResBlock3D(d)
        self.vq = VectorQuantizer(K, d, beta)
        self.dec1 = nn.ConvTranspose3d(d, d, 3, padding=1)
        self.dec2 = nn.Sequential(nn.Conv3d(2 * d, d, 3, padding=1), nn.ReLU(),
                                  nn.ConvTranspose3d(d, 64, 4, s, padding=1))
        self.dec3 = nn.Sequential(nn.Conv3d(128, 64, 3, padding=1), nn.ReLU(),
                                  nn.ConvTranspose3d(64, 3, 4, s, padding=1))

    def _conv(self, seq, x):
        if self.temporal_pad == "same":  # pad time by (1, 2) so T is preserved by the k=4 conv
            x = F.pad(x, (0, 0, 0, 0, 1, 2))
        return seq(x)

    @staticmethod
    def _t(x, T):  # transposed k=4/pad=1 with temporal stride 1 adds a frame; trim to T
        return x[:, :, :T]

    def encode(self, x):
        s1 = self._conv(self.enc1, x)
        s2 = self._conv(self.enc2, s1)
        return self.res1(s2), s1, s2

    def forward(self, x):  # x: (B, 3, 30, 64, 64) in [0, 1]
        z, s1, s2 = self.encode(x)
        zq, vq_loss, idx, ppl = self.vq(z)
        d1 = self.dec1(zq)
        d2 = self.dec2(torch.cat([d1, s2], 1))
        if self.temporal_pad == "same":
            d2 = self._t(d2, s1.shape[2])
        d3 = self.dec3(torch.cat([d2, s1], 1))
        if self.temporal_pad == "same":
            d3 = self._t(d3, x.shape[2])
        return torch.sigmoid(d3), vq_loss, idx, ppl
