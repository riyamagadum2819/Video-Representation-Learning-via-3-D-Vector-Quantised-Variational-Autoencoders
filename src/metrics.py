import torch
from skimage.metrics import structural_similarity


def psnr(x, y):  # tensors in [0, 1]
    return 10 * torch.log10(1.0 / torch.mean((x - y) ** 2))


def ssim_frame(x, y):  # (3, H, W) tensors in [0, 1]
    return structural_similarity(x.permute(1, 2, 0).cpu().numpy(), y.permute(1, 2, 0).cpu().numpy(),
                                 channel_axis=2, data_range=1.0)


def rate_analysis(T=30, H=64, W=64, Hp=16, Wp=16, K=1024):
    import math
    bits = T * Hp * Wp * math.log2(K)
    return {"tokens": T * Hp * Wp, "bytes": bits / 8, "compression": T * H * W * 3 / (bits / 8),
            "bpp": bits / (T * H * W)}
