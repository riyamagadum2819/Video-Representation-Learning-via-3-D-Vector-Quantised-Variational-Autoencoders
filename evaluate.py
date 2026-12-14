"""Evaluate on the 256-clip held-out test split: PSNR/SSIM at t=8, all-frame MSE, per-frame PSNR, codebook usage."""
import argparse, torch, numpy as np
from torch.utils.data import DataLoader
from src.model import BAIRVQVAEStrong
from src.data import BAIRTFRecords, split_files
from src.metrics import psnr, ssim_frame, rate_analysis

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--ckpt", default="results/best_model.pt")
p.add_argument("--temporal-pad", default="same", choices=["same", "symmetric"])
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = BAIRVQVAEStrong(temporal_pad=a.temporal_pad).to(dev); m.load_state_dict(torch.load(a.ckpt, map_location=dev)); m.eval()
ps8, ss8, mse, perframe, counts = [], [], [], [], torch.zeros(1024)
with torch.no_grad():
    for x in DataLoader(BAIRTFRecords(split_files(a.data, "test")), batch_size=16):
        x = x.to(dev); xh, _, idx, _ = m(x)
        counts += torch.bincount(idx.flatten().cpu(), minlength=1024).float()
        for b in range(len(x)):
            ps8.append(psnr(x[b, :, 8], xh[b, :, 8]).item()); ss8.append(ssim_frame(x[b, :, 8], xh[b, :, 8]))
            mse.append(((x[b] - xh[b]) ** 2).mean().item())
            perframe.append([psnr(x[b, :, t], xh[b, :, t]).item() for t in range(30)])
print(f"PSNR@t=8 {np.mean(ps8):.2f}±{np.std(ps8):.2f} dB | SSIM@t=8 {np.mean(ss8):.4f} | MSE {np.mean(mse):.2e}")
print("per-frame PSNR:", np.round(np.mean(perframe, 0), 2))
pr = counts / counts.sum()
print("perplexity", float(torch.exp(-(pr * torch.log(pr + 1e-10)).sum())), "| rate", rate_analysis())
