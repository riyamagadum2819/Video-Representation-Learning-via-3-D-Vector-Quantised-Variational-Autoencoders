# ============================================================
# VQ-VAE for BAIR Robot Pushing Dataset
# GenAI Project — Colab T4 Optimized
# Architecture: 3D CNN Encoder → Dynamic VQ → 3D CNN Decoder
# ============================================================
# SETUP: Run this first in Colab:
#   !pip install tensorflow-datasets lpips torch torchvision tqdm
# ============================================================

import os, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
from torchvision.utils import make_grid, save_image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ─── try to import lpips (perceptual loss) ───────────────────
try:
    import lpips
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False
    print("⚠️  lpips not found. Install with: pip install lpips")

# ─── try to import skimage for PSNR/SSIM ─────────────────────
try:
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

# ─── device ──────────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Using device: {DEVICE}")


# ============================================================
# CONFIG — tweak these without touching anything else
# ============================================================
class CFG:
    # Data
    IMG_SIZE       = 64          # spatial size (64×64)
    T_FRAMES       = 16          # temporal clip length
    CHANNELS       = 3           # RGB

    # Training
    BATCH_SIZE     = 4           # safe for T4 16 GB
    EPOCHS         = 30
    LR             = 3e-4
    GRAD_CLIP      = 1.0

    # VQ-VAE
    LATENT_DIM     = 256         # encoder output channels
    CODEBOOK_SIZE  = 512         # number of codebook vectors
    COMMITMENT_BETA= 0.25        # commitment loss weight
    RESET_THRESHOLD= 1.0         # avg usage below this → reset that code
    RESET_EVERY    = 50          # batches between codebook usage checks

    # Loss weights
    W_RECON        = 1.0
    W_COMMIT       = 0.25
    W_ENTROPY      = 0.1
    W_LPIPS        = 0.1

    # Dataset  (will use tensorflow_datasets streaming — no full download)
    DATASET_NAME   = "bair_robot_pushing_small"   # ~500 MB
    TRAIN_STEPS    = 2000        # max steps per epoch (subset for speed)
    VAL_STEPS      = 200

    # Paths (Colab)
    SAVE_DIR       = "/content/vqvae_checkpoints"
    SAMPLE_DIR     = "/content/vqvae_samples"

os.makedirs(CFG.SAVE_DIR, exist_ok=True)
os.makedirs(CFG.SAMPLE_DIR, exist_ok=True)


# ============================================================
# DATASET — BAIR via tensorflow_datasets (no manual download)
# ============================================================
class BAIRDataset(Dataset):
    """
    Streams BAIR robot pushing clips from tensorflow_datasets.
    Each item → (T, C, H, W) float tensor in [0, 1].
    Action vector → (T, 4)  [x, y, z, gripper] normalised to [0,1].
    """
    def __init__(self, split="train", max_samples=5000):
        super().__init__()
        import tensorflow_datasets as tfds
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')   # let PyTorch own the GPU

        print(f"⏳ Loading BAIR ({split}) — first run downloads ~500 MB …")
        ds = tfds.load(CFG.DATASET_NAME, split=split, shuffle_files=(split=="train"))

        self.clips  = []
        self.actions= []

        for ep in tqdm(ds.take(max_samples), desc="Caching episodes"):
            frames = ep["image_main"].numpy()          # (T, H, W, C) uint8
            acts   = ep["action"].numpy()              # (T, 4) float

            # resize + normalise
            resized = []
            for f in frames:
                img = T.functional.resize(
                    torch.from_numpy(f).permute(2,0,1),   # C H W
                    [CFG.IMG_SIZE, CFG.IMG_SIZE]
                ).float() / 255.0
                resized.append(img)

            clip = torch.stack(resized)  # (T, C, H, W)

            # pad / trim to CFG.T_FRAMES
            T_ep = clip.shape[0]
            if T_ep >= CFG.T_FRAMES:
                # random temporal crop
                start = random.randint(0, T_ep - CFG.T_FRAMES)
                clip  = clip[start:start+CFG.T_FRAMES]
                acts  = acts[start:start+CFG.T_FRAMES]
            else:
                pad = CFG.T_FRAMES - T_ep
                clip = torch.cat([clip, clip[-1:].repeat(pad,1,1,1)], 0)
                acts = np.vstack([acts, np.tile(acts[-1], (pad,1))])

            # normalise actions to [0,1]
            acts = (acts - acts.min(0)) / (acts.ptp(0) + 1e-8)

            self.clips.append(clip)
            self.actions.append(torch.tensor(acts, dtype=torch.float32))

        print(f"✅ Cached {len(self.clips)} clips.")

    def __len__(self):  return len(self.clips)
    def __getitem__(self, i):
        return self.clips[i], self.actions[i]


# ============================================================
# MODEL
# ============================================================

# ── helpers ──────────────────────────────────────────────────
def conv3d_bn_relu(in_ch, out_ch, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, k, stride=s, padding=p, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.SiLU()
    )

class ResBlock3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(ch),
            nn.SiLU(),
            nn.Conv3d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(ch),
        )
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(x + self.block(x))


# ── Encoder ──────────────────────────────────────────────────
class Encoder3D(nn.Module):
    """
    Input : (B, C, T, H, W)  — B×3×16×64×64
    Output: (B, LATENT_DIM, T//4, H//4, W//4)  — B×256×4×16×16
    """
    def __init__(self, in_ch=3, latent_dim=CFG.LATENT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            conv3d_bn_relu(in_ch,  64,  k=(1,3,3), s=(1,2,2), p=(0,1,1)),  # spatial ↓2
            conv3d_bn_relu(64,     128, k=(3,3,3), s=(2,2,2), p=(1,1,1)),  # spatial ↓2, temporal ↓2
            ResBlock3D(128),
            conv3d_bn_relu(128,    256, k=(3,3,3), s=(2,1,1), p=(1,1,1)),  # temporal ↓2
            ResBlock3D(256),
            nn.Conv3d(256, latent_dim, 1),                                  # project
        )

    def forward(self, x):
        return self.net(x)   # (B, LATENT_DIM, T//4, H//4, W//4)


# ── Dynamic VQ ───────────────────────────────────────────────
class DynamicVectorQuantizer(nn.Module):
    """
    VQ with EMA codebook update + dynamic reset for collapsed codes.
    """
    def __init__(self, num_codes=CFG.CODEBOOK_SIZE, code_dim=CFG.LATENT_DIM,
                 beta=CFG.COMMITMENT_BETA):
        super().__init__()
        self.K   = num_codes
        self.D   = code_dim
        self.beta= beta

        # codebook
        self.codebook = nn.Embedding(self.K, self.D)
        nn.init.uniform_(self.codebook.weight, -1/self.K, 1/self.K)

        # usage tracking (for dynamic reset)
        self.register_buffer("usage_count", torch.zeros(self.K))
        self.batch_since_reset = 0

    def forward(self, z):
        """
        z: (B, D, T, H, W)
        returns: z_q (same shape), loss scalar, indices (B,T,H,W)
        """
        B, D, T, H, W = z.shape

        # flatten spatial+temporal → (N, D)
        z_flat = z.permute(0,2,3,4,1).reshape(-1, D)    # (N, D)

        # L2 distance to codebook
        dist = (
            z_flat.pow(2).sum(1, keepdim=True)
            - 2 * z_flat @ self.codebook.weight.T
            + self.codebook.weight.pow(2).sum(1)
        )                                                 # (N, K)

        indices = dist.argmin(1)                          # (N,)

        # update usage counts
        with torch.no_grad():
            counts = torch.bincount(indices, minlength=self.K).float()
            self.usage_count = 0.99 * self.usage_count + 0.01 * counts

        # look up
        z_q_flat = self.codebook(indices)                 # (N, D)
        z_q = z_q_flat.view(B, T, H, W, D).permute(0,4,1,2,3)  # (B,D,T,H,W)

        # straight-through estimator
        z_q_st = z + (z_q - z).detach()

        # losses
        codebook_loss  = F.mse_loss(z_q.detach(), z)      # commitment
        commitment_loss= F.mse_loss(z_q, z.detach())       # codebook
        vq_loss = codebook_loss + self.beta * commitment_loss

        # entropy bonus: encourage uniform usage
        probs = self.usage_count / (self.usage_count.sum() + 1e-8)
        entropy_loss = -(probs * (probs + 1e-8).log()).sum()   # want HIGH entropy

        # reshape indices back
        indices = indices.view(B, T, H, W)

        return z_q_st, vq_loss, -entropy_loss, indices  # note: we minimise -entropy

    @torch.no_grad()
    def dynamic_reset(self, z_flat):
        """
        Reset dead codes (usage below threshold) to random encoder outputs.
        Call every CFG.RESET_EVERY batches.
        """
        dead_mask = self.usage_count < CFG.RESET_THRESHOLD
        n_dead    = dead_mask.sum().item()
        if n_dead == 0:
            return 0

        # pick random encoder vectors as new codes
        rand_idx  = torch.randint(0, z_flat.shape[0], (n_dead,), device=z_flat.device)
        new_codes = z_flat[rand_idx]

        self.codebook.weight.data[dead_mask] = new_codes
        self.usage_count[dead_mask]           = CFG.RESET_THRESHOLD
        return n_dead

    def codebook_usage_pct(self):
        active = (self.usage_count > CFG.RESET_THRESHOLD).sum().item()
        return 100.0 * active / self.K


# ── Decoder ──────────────────────────────────────────────────
class Decoder3D(nn.Module):
    """
    Input : (B, LATENT_DIM, T//4, H//4, W//4)
    Output: (B, 3, T, H, W)
    """
    def __init__(self, latent_dim=CFG.LATENT_DIM, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(latent_dim, 256, 1),
            ResBlock3D(256),
            nn.ConvTranspose3d(256, 128, k=(3,3,3), stride=(2,2,2), padding=1, output_padding=1),
            nn.SiLU(),
            ResBlock3D(128),
            nn.ConvTranspose3d(128, 64, k=(3,3,3), stride=(2,1,1), padding=1, output_padding=(1,0,0)),
            nn.SiLU(),
            nn.ConvTranspose3d(64, 32, k=(1,3,3), stride=(1,2,2), padding=(0,1,1), output_padding=(0,1,1)),
            nn.SiLU(),
            nn.Conv3d(32, out_ch, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z_q):
        return self.net(z_q)


# ── Full VQ-VAE ───────────────────────────────────────────────
class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder3D()
        self.vq      = DynamicVectorQuantizer()
        self.decoder = Decoder3D()

    def forward(self, x):
        """
        x: (B, T, C, H, W)  →  rearrange to (B, C, T, H, W) for 3D conv
        """
        # (B, T, C, H, W) → (B, C, T, H, W)
        x_3d = x.permute(0, 2, 1, 3, 4)

        z       = self.encoder(x_3d)
        z_q, vq_loss, entropy_loss, indices = self.vq(z)
        x_recon = self.decoder(z_q)   # (B, C, T, H, W)

        # back to (B, T, C, H, W)
        x_recon = x_recon.permute(0, 2, 1, 3, 4)

        return x_recon, vq_loss, entropy_loss, indices

    def encode_indices(self, x):
        x_3d = x.permute(0, 2, 1, 3, 4)
        z    = self.encoder(x_3d)
        _, _, _, indices = self.vq(z)
        return indices

    def decode_indices(self, indices):
        z_q = self.vq.codebook(indices).permute(0, 4, 1, 2, 3)
        return self.decoder(z_q).permute(0, 2, 1, 3, 4)


# ============================================================
# METRICS
# ============================================================
def compute_psnr_ssim(real, fake):
    """real, fake: (B, T, C, H, W) float [0,1]"""
    real_np = real.detach().cpu().numpy()
    fake_np = fake.detach().cpu().numpy()

    psnr_vals, ssim_vals = [], []
    B, T = real_np.shape[:2]

    for b in range(B):
        for t in range(T):
            r = real_np[b, t].transpose(1,2,0)   # H W C
            f = fake_np[b, t].transpose(1,2,0)
            if SKIMAGE_AVAILABLE:
                psnr_vals.append(psnr_fn(r, f, data_range=1.0))
                ssim_vals.append(ssim_fn(r, f, data_range=1.0, channel_axis=2))
            else:
                mse = np.mean((r - f)**2)
                psnr_vals.append(10*np.log10(1.0 / (mse + 1e-8)))
                ssim_vals.append(1 - mse)   # approximate

    return np.mean(psnr_vals), np.mean(ssim_vals)


class LPIPSMetric:
    def __init__(self):
        if LPIPS_AVAILABLE:
            self.model = lpips.LPIPS(net="alex").to(DEVICE)
        else:
            self.model = None

    @torch.no_grad()
    def __call__(self, real, fake):
        """(B, T, C, H, W) → scalar"""
        if self.model is None:
            return float("nan")

        B, T, C, H, W = real.shape
        r = real.view(B*T, C, H, W) * 2 - 1   # lpips expects [-1,1]
        f = fake.view(B*T, C, H, W) * 2 - 1
        return self.model(r, f).mean().item()


# ============================================================
# TRAINING
# ============================================================
def train_one_epoch(model, loader, optimizer, lpips_metric, epoch):
    model.train()
    total = {"recon":0, "vq":0, "entropy":0, "lpips":0, "total":0}
    n = 0

    for step, (clips, actions) in enumerate(tqdm(loader, desc=f"Epoch {epoch+1}")):
        if step >= CFG.TRAIN_STEPS: break

        clips = clips.to(DEVICE)    # (B, T, C, H, W)

        x_recon, vq_loss, entropy_loss, indices = model(clips)

        # reconstruction loss (MSE)
        recon_loss = F.mse_loss(x_recon, clips)

        # perceptual loss (sample frames to save memory)
        if LPIPS_AVAILABLE and random.random() < 0.3:   # 30% of steps
            lp_loss = lpips_metric(clips[:, ::4], x_recon[:, ::4])
        else:
            lp_loss = torch.tensor(0.0, device=DEVICE)

        loss = (CFG.W_RECON    * recon_loss
              + CFG.W_COMMIT   * vq_loss
              + CFG.W_ENTROPY  * entropy_loss
              + CFG.W_LPIPS    * lp_loss)

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
        optimizer.step()

        # dynamic codebook reset
        model.vq.batch_since_reset += 1
        if model.vq.batch_since_reset >= CFG.RESET_EVERY:
            with torch.no_grad():
                z = model.encoder(clips.permute(0,2,1,3,4))
                z_flat = z.permute(0,2,3,4,1).reshape(-1, CFG.LATENT_DIM)
                n_reset = model.vq.dynamic_reset(z_flat)
            model.vq.batch_since_reset = 0
            if n_reset > 0:
                tqdm.write(f"  🔄 Reset {n_reset} dead codes")

        total["recon"]   += recon_loss.item()
        total["vq"]      += vq_loss.item()
        total["entropy"] += entropy_loss.item()
        total["lpips"]   += lp_loss.item() if isinstance(lp_loss, float) else lp_loss.item()
        total["total"]   += loss.item()
        n += 1

    return {k: v/n for k,v in total.items()}


@torch.no_grad()
def validate(model, loader, lpips_metric, epoch):
    model.eval()
    psnr_list, ssim_list, lpips_list = [], [], []

    for step, (clips, _) in enumerate(loader):
        if step >= CFG.VAL_STEPS: break
        clips = clips.to(DEVICE)
        x_recon, _, _, _ = model(clips)

        p, s = compute_psnr_ssim(clips, x_recon)
        psnr_list.append(p)
        ssim_list.append(s)
        lp = lpips_metric(clips[:, ::4], x_recon[:, ::4])
        if not math.isnan(lp):
            lpips_list.append(lp)

    # save visual samples (side-by-side: real vs reconstructed)
    save_comparison(clips, x_recon, epoch)

    return {
        "psnr" : np.mean(psnr_list),
        "ssim" : np.mean(ssim_list),
        "lpips": np.mean(lpips_list) if lpips_list else float("nan"),
        "codebook_usage": model.vq.codebook_usage_pct(),
    }


def save_comparison(real, fake, epoch, n_frames=8):
    """Save a side-by-side grid: real (top) vs reconstructed (bottom)"""
    B, T, C, H, W = real.shape
    frame_idx = np.linspace(0, T-1, n_frames, dtype=int)

    rows = []
    for fi in frame_idx:
        rows.append(real[0, fi].cpu())   # real frame
    for fi in frame_idx:
        rows.append(fake[0, fi].cpu())   # recon frame

    grid = make_grid(rows, nrow=n_frames, padding=2)
    save_image(grid, f"{CFG.SAMPLE_DIR}/epoch_{epoch+1:03d}.png")


# ============================================================
# MAIN — run this cell in Colab
# ============================================================
def main():
    print("=" * 55)
    print("  VQ-VAE · BAIR Robot Pushing · Colab T4")
    print("=" * 55)

    # ── Data ────────────────────────────────────────────────
    print("\n📦 Loading datasets …")
    train_ds = BAIRDataset(split="train", max_samples=3000)
    val_ds   = BAIRDataset(split="test",  max_samples=300)

    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE,
                              shuffle=True,  num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=CFG.BATCH_SIZE,
                              shuffle=False, num_workers=2, pin_memory=True)

    # ── Model ───────────────────────────────────────────────
    model = VQVAE().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n🧠 Model params: {n_params/1e6:.2f} M")

    optimizer    = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=1e-4)
    scheduler    = torch.optim.lr_scheduler.CosineAnnealingLR(
                       optimizer, T_max=CFG.EPOCHS, eta_min=1e-5)
    lpips_metric = LPIPSMetric()

    # ── Training loop ───────────────────────────────────────
    history = {"train_loss":[], "psnr":[], "ssim":[], "lpips":[], "codebook":[]}
    best_psnr = 0.0

    for epoch in range(CFG.EPOCHS):
        t0 = time.time()

        train_metrics = train_one_epoch(model, train_loader, optimizer, lpips_metric, epoch)
        val_metrics   = validate(model, val_loader, lpips_metric, epoch)
        scheduler.step()

        elapsed = time.time() - t0

        print(f"\n📊 Epoch {epoch+1:02d}/{CFG.EPOCHS} ({elapsed:.0f}s)")
        print(f"   Train  → loss={train_metrics['total']:.4f}  "
              f"recon={train_metrics['recon']:.4f}  "
              f"vq={train_metrics['vq']:.4f}")
        print(f"   Val    → PSNR={val_metrics['psnr']:.2f}  "
              f"SSIM={val_metrics['ssim']:.4f}  "
              f"LPIPS={val_metrics['lpips']:.4f}")
        print(f"   Codebook usage: {val_metrics['codebook_usage']:.1f}%")

        history["train_loss"].append(train_metrics["total"])
        history["psnr"].append(val_metrics["psnr"])
        history["ssim"].append(val_metrics["ssim"])
        history["lpips"].append(val_metrics["lpips"])
        history["codebook"].append(val_metrics["codebook_usage"])

        # save best
        if val_metrics["psnr"] > best_psnr:
            best_psnr = val_metrics["psnr"]
            ckpt = {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "psnr": best_psnr,
                "cfg": CFG.__dict__,
            }
            torch.save(ckpt, f"{CFG.SAVE_DIR}/best_model.pt")
            print(f"   💾 Saved best model (PSNR={best_psnr:.2f})")

    plot_history(history)
    print("\n✅ Training complete!")
    print(f"   Best PSNR : {best_psnr:.2f} dB")


# ── Plot training curves ──────────────────────────────────────
def plot_history(history):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("VQ-VAE Training History", fontsize=14, fontweight="bold")

    axes[0,0].plot(history["train_loss"])
    axes[0,0].set_title("Train Loss"); axes[0,0].set_xlabel("Epoch")

    axes[0,1].plot(history["psnr"], color="green")
    axes[0,1].set_title("PSNR (dB) ↑"); axes[0,1].set_xlabel("Epoch")
    axes[0,1].axhline(28, linestyle="--", color="red", alpha=0.5, label="Target 28 dB")
    axes[0,1].legend()

    axes[1,0].plot(history["ssim"], color="orange")
    axes[1,0].set_title("SSIM ↑"); axes[1,0].set_xlabel("Epoch")

    axes[1,1].plot(history["codebook"], color="purple")
    axes[1,1].set_title("Codebook Usage % ↑ (want 100%)")
    axes[1,1].set_xlabel("Epoch"); axes[1,1].set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(f"{CFG.SAVE_DIR}/training_curves.png", dpi=150)
    plt.show()


# ── Quick sanity-check (no dataset needed) ───────────────────
def sanity_check():
    print("🔬 Sanity check — forward pass with random data …")
    model = VQVAE().to(DEVICE)
    dummy = torch.randn(2, CFG.T_FRAMES, CFG.CHANNELS, CFG.IMG_SIZE, CFG.IMG_SIZE).to(DEVICE)
    recon, vq_loss, ent_loss, idx = model(dummy)
    print(f"   Input shape  : {dummy.shape}")
    print(f"   Recon shape  : {recon.shape}")
    print(f"   VQ loss      : {vq_loss.item():.4f}")
    print(f"   Entropy loss : {ent_loss.item():.4f}")
    print(f"   Index shape  : {idx.shape}")
    print(f"   Codebook usage: {model.vq.codebook_usage_pct():.1f}%")
    print("✅ Sanity check passed!")
    return model


# ============================================================
# HOW TO USE IN COLAB — copy these cells:
# ============================================================
# Cell 1 — Install
# !pip install tensorflow tensorflow-datasets lpips scikit-image tqdm -q
#
# Cell 2 — Run sanity check first
# sanity_check()
#
# Cell 3 — Full training
# main()
#
# Cell 4 — Load best model and evaluate
# ckpt = torch.load("/content/vqvae_checkpoints/best_model.pt")
# model = VQVAE().to(DEVICE)
# model.load_state_dict(ckpt["model_state"])
# model.eval()
# print(f"Best PSNR: {ckpt['psnr']:.2f} dB")
# ============================================================

if __name__ == "__main__":
    sanity_check()
    # Uncomment to train:
    # main()
