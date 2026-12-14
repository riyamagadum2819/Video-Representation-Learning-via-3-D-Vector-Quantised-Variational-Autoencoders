"""Regenerate all data-driven figures as vector PDFs from the real training
artifacts (history.json, test_metrics.json, best_model.pt). No GPU required."""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.grid": True, "grid.alpha": 0.3,
    "grid.linewidth": 0.4, "axes.linewidth": 0.6, "lines.linewidth": 1.3,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
D, OUT = "results", "figures"
H = json.load(open(f"{D}/history.json"))
M = json.load(open(f"{D}/test_metrics.json"))
U = np.load(f"{D}/codebook_usage.npy")
ep = np.arange(1, len(H["train_loss"]) + 1)

# ---- Fig: training dynamics (4 panels) -------------------------------------
fig, ax = plt.subplots(1, 4, figsize=(9.6, 2.05))
ax[0].semilogy(ep, H["train_loss"], color="#1f4e79", marker="o", ms=2.5)
ax[0].set(xlabel="Epoch", ylabel="Training MSE loss", title="(a) Reconstruction loss")
ax[1].plot(ep, H["val_psnr"], color="#a63603", marker="o", ms=2.5)
ax[1].axhline(max(H["val_psnr"]), ls="--", lw=0.7, color="grey")
ax[1].set(xlabel="Epoch", ylabel="Validation PSNR (dB)", title="(b) Validation PSNR")
ax[2].plot(ep, H["val_ssim"], color="#276419", marker="o", ms=2.5)
ax[2].set(xlabel="Epoch", ylabel="Validation SSIM", title="(c) Validation SSIM")
ax[3].plot(ep, H["perplexity"], color="#54278f", marker="o", ms=2.5)
ax[3].set(xlabel="Epoch", ylabel="Codebook perplexity", title="(d) Codebook perplexity")
ax[3].set_ylim(0, 1100)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_training.pdf"); plt.close(fig)

# ---- Fig: per-frame metrics ------------------------------------------------
t = np.arange(30); p = np.array(M["per_frame_psnr"]); s = np.array(M["per_frame_ssim"])
fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.3))
ax[0].plot(t, p, color="#1f4e79", marker="o", ms=3)
ax[0].axhline(p.mean(), ls="--", lw=0.8, color="grey", label=f"mean {p.mean():.2f} dB")
ax[0].fill_between([0, 2], p.min()-1, p.max()+1, color="#d62728", alpha=.10)
ax[0].fill_between([27, 29], p.min()-1, p.max()+1, color="#d62728", alpha=.10,
                   label="zero-padded boundary")
ax[0].set(xlabel="Frame index $t$", ylabel="PSNR (dB)", title="(a) Per-frame PSNR",
          ylim=(p.min()-0.7, p.max()+0.7)); ax[0].legend(loc="lower center", frameon=False)
ax[1].plot(t, s, color="#276419", marker="o", ms=3)
ax[1].axhline(s.mean(), ls="--", lw=0.8, color="grey", label=f"mean {s.mean():.4f}")
ax[1].fill_between([0, 2], s.min()-.01, s.max()+.01, color="#d62728", alpha=.10)
ax[1].fill_between([27, 29], s.min()-.01, s.max()+.01, color="#d62728", alpha=.10,
                   label="zero-padded boundary")
ax[1].set(xlabel="Frame index $t$", ylabel="SSIM", title="(b) Per-frame SSIM",
          ylim=(s.min()-0.004, s.max()+0.004)); ax[1].legend(loc="lower center", frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_perframe.pdf"); plt.close(fig)

# ---- Fig: codebook utilisation --------------------------------------------
srt = np.sort(U)[::-1]; frac = srt / srt.sum(); cum = np.cumsum(frac)
n50, n90 = int((cum < .5).sum()+1), int((cum < .9).sum()+1)
ppl = float(np.exp(-(frac*np.log(np.clip(frac, 1e-12, None))).sum()))
fig, ax = plt.subplots(1, 2, figsize=(9.6, 2.3))
ax[0].semilogy(np.arange(1, 1025), srt, color="#54278f")
ax[0].axhline(0.01, ls="--", lw=0.8, color="#d62728", label="reset threshold (0.01)")
ax[0].set(xlabel="Code rank", ylabel="EMA usage", title="(a) Sorted code usage", xlim=(0, 1024))
ax[0].legend(frameon=False)
ax[1].plot(np.arange(1, 1025), 100*cum, color="#1f4e79")
for n, c in ((n50, "#a63603"), (n90, "#276419")):
    ax[1].axvline(n, ls=":", lw=0.9, color=c)
ax[1].axvline(ppl, ls="--", lw=0.9, color="grey")
ax[1].set(xlabel="Number of codes (ranked)", ylabel="Cumulative usage (%)",
          title="(b) Usage concentration", xlim=(0, 1024), ylim=(0, 101))
ax[1].annotate(f"{n50} codes = 50%", (n50, 50), (n50+70, 40), fontsize=6.5,
               arrowprops=dict(arrowstyle="->", lw=0.6, color="#a63603"))
ax[1].annotate(f"{n90} codes = 90%", (n90, 90), (n90+90, 72), fontsize=6.5,
               arrowprops=dict(arrowstyle="->", lw=0.6, color="#276419"))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_codebook.pdf"); plt.close(fig)

print(f"perplexity={ppl:.2f}  n50={n50}  n90={n90}  "
      f"min_usage={U.min():.4f}  dead@0.01={(U<0.01).sum()}")
print("wrote fig_training.pdf, fig_perframe.pdf, fig_codebook.pdf")
