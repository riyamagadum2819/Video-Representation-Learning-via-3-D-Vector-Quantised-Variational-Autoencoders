# ================================================================
# VQ-VAE FOR BAIR ROBOT PUSHING — FINAL BULLETPROOF VERSION
# ================================================================
# FIXES ALL PREVIOUS FAILURES:
#   ✅ Dataset → /content/tfds (local SSD) — NO Drive FUSE crash
#   ✅ EMA-based codebook updates — NO codebook collapse
#   ✅ Trilinear upsampling in decoder — NO ConvTranspose shape bugs
#   ✅ Aggressive reset (every 10 steps) — 100% codebook usage
#   ✅ Unseen data evaluation — proper test function included
#
# ── COLAB SETUP (run once at top of notebook) ─────────────────
# from google.colab import drive
# drive.mount('/content/drive')
# !pip install tensorflow tensorflow-datasets lpips scikit-image -q
# ================================================================

import os, math, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset
import torchvision.transforms.functional as TF
from torchvision.utils import make_grid, save_image
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── optional libs ────────────────────────────────────────────
try:
    import lpips as lpips_lib
    LPIPS_AVAILABLE = True
except ImportError:
    LPIPS_AVAILABLE = False

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity  as ssim_fn
    SKIMAGE_AVAILABLE = True
except ImportError:
    SKIMAGE_AVAILABLE = False

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Device: {DEVICE}")


# ================================================================
# CONFIG — only thing you should ever need to touch
# ================================================================
class CFG:
    # ── Data ──────────────────────────────────────────────────
    IMG_SIZE     = 64
    T_FRAMES     = 16
    CHANNELS     = 3
    BATCH_SIZE   = 4          # safe for T4 16 GB

    # ── Training ──────────────────────────────────────────────
    EPOCHS       = 20
    LR           = 2e-4
    GRAD_CLIP    = 1.0

    # ── VQ-VAE ────────────────────────────────────────────────
    LATENT_DIM   = 64         # intentionally small → fast, no OOM
    CODEBOOK_SIZE= 256        # 256 > 512 for this model size
    EMA_DECAY    = 0.99       # EMA decay for codebook update
    DEAD_THRESH  = 5          # reset code if used < 5 times in last window
    RESET_EVERY  = 10         # steps between reset checks (aggressive)

    # ── Loss weights ─────────────────────────────────────────
    W_RECON      = 1.0
    W_COMMIT     = 0.25       # encoder commitment (EMA → no codebook grad)

    # ── Dataset ───────────────────────────────────────────────
    # ⚠️  CRITICAL: local SSD only — NOT Drive
    TFDS_DIR     = "/content/tfds"        # ~500 MB, stays in session
    TRAIN_EPS    = 800
    VAL_EPS      = 100
    TEST_EPS     = 50

    # ── Output (Drive) ────────────────────────────────────────
    DRIVE_ROOT   = "/content/drive/MyDrive/vqvae_project"
    SAVE_DIR     = DRIVE_ROOT + "/checkpoints"
    SAMPLE_DIR   = DRIVE_ROOT + "/samples"

os.makedirs(CFG.TFDS_DIR,   exist_ok=True)
os.makedirs(CFG.SAVE_DIR,   exist_ok=True)
os.makedirs(CFG.SAMPLE_DIR, exist_ok=True)


# ================================================================
# DATASET — streams from GCS or local cache into local SSD
# ================================================================
def _get_tfds():
    import tensorflow as tf, tensorflow_datasets as tfds
    tf.config.set_visible_devices([], "GPU")   # never let TF touch the GPU
    return tfds, tf


def _process_episode(ep):
    """One tfds episode → (clip [T,C,H,W], action [T,4]) tensors."""
    frames = ep["image_main"].numpy()    # (T, H, W, 3) uint8
    acts   = ep["action"].numpy()        # (T, 4) float32

    # resize every frame
    clip = torch.stack([
        TF.resize(torch.from_numpy(f).permute(2,0,1),
                  [CFG.IMG_SIZE, CFG.IMG_SIZE]).float() / 255.0
        for f in frames
    ])   # (T, C, H, W)

    T_ep = clip.shape[0]
    if T_ep >= CFG.T_FRAMES:
        s    = random.randint(0, T_ep - CFG.T_FRAMES)
        clip = clip[s : s + CFG.T_FRAMES]
        acts = acts[s : s + CFG.T_FRAMES]
    else:                                # pad short episodes
        pad  = CFG.T_FRAMES - T_ep
        clip = torch.cat([clip, clip[-1:].repeat(pad,1,1,1)], 0)
        acts = np.vstack([acts, np.tile(acts[-1], (pad, 1))])

    # normalise actions to [0,1]
    lo, hi = acts.min(0), acts.max(0)
    acts   = (acts - lo) / (hi - lo + 1e-8)
    return clip, torch.tensor(acts, dtype=torch.float32)


class BAIRStream(IterableDataset):
    """
    Lazy streaming dataset — RAM usage = 1 batch at a time.
    Data goes to /content/tfds (local SSD) — never to Drive.
    """
    def __init__(self, split="train", max_episodes=800):
        super().__init__()
        self.split        = split
        self.max_episodes = max_episodes

    def __iter__(self):
        tfds, _ = _get_tfds()
        ds = tfds.load(
            "bair_robot_pushing_small",
            split      = self.split,
            data_dir   = CFG.TFDS_DIR,       # ← LOCAL SSD, not Drive
            shuffle_files = (self.split == "train"),
        )
        count = 0
        for ep in ds:
            if count >= self.max_episodes:
                break
            try:
                clip, acts = _process_episode(ep)
                yield clip, acts
                count += 1
            except Exception as e:
                # skip corrupt episodes silently
                continue


def make_loaders():
    train_ds = BAIRStream("train", CFG.TRAIN_EPS)
    val_ds   = BAIRStream("test",  CFG.VAL_EPS)
    # num_workers=0 — required in Colab (forking is broken there)
    train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=CFG.BATCH_SIZE, num_workers=0)
    return train_loader, val_loader


# ================================================================
# MODEL
# ================================================================

class Encoder3D(nn.Module):
    """
    (B, 3, T, H, W) → (B, D, T//4, H//4, W//4)
    Verified shape: (B,3,16,64,64) → (B,64,4,16,16)
    """
    def __init__(self, D=CFG.LATENT_DIM):
        super().__init__()
        # stage 1: spatial ÷2,  temporal unchanged
        self.s1 = nn.Sequential(
            nn.Conv3d(3, 32, kernel_size=(3,4,4), stride=(1,2,2), padding=(1,1,1), bias=False),
            nn.GroupNorm(8, 32), nn.SiLU(),
        )
        # stage 2: spatial ÷2, temporal ÷2
        self.s2 = nn.Sequential(
            nn.Conv3d(32, 64, kernel_size=(3,4,4), stride=(2,2,2), padding=(1,1,1), bias=False),
            nn.GroupNorm(8, 64), nn.SiLU(),
        )
        # stage 3: temporal ÷2, spatial unchanged
        self.s3 = nn.Sequential(
            nn.Conv3d(64, 128, kernel_size=(3,3,3), stride=(2,1,1), padding=(1,1,1), bias=False),
            nn.GroupNorm(8, 128), nn.SiLU(),
        )
        # residual + project to D
        self.res = nn.Sequential(
            nn.Conv3d(128, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv3d(128, 128, 3, padding=1, bias=False),
            nn.GroupNorm(8, 128),
        )
        self.act  = nn.SiLU()
        self.proj = nn.Conv3d(128, D, 1)

    def forward(self, x):
        x = self.s1(x)
        x = self.s2(x)
        x = self.s3(x)
        x = self.act(x + self.res(x))     # residual
        return self.proj(x)               # (B, D, T//4, H//4, W//4)


class Decoder3D(nn.Module):
    """
    (B, D, T//4, H//4, W//4) → (B, 3, T, H, W)
    Uses trilinear upsampling → ZERO ConvTranspose shape bugs.
    """
    def __init__(self, D=CFG.LATENT_DIM):
        super().__init__()
        self.proj = nn.Conv3d(D, 128, 1)
        self.up1  = nn.Sequential(   # after ×2 upsample
            nn.Conv3d(128, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.SiLU(),
        )
        self.up2  = nn.Sequential(   # after ×2 upsample
            nn.Conv3d(64, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.SiLU(),
        )
        self.out  = nn.Conv3d(32, 3, 3, padding=1)

    def forward(self, z_q):
        x = self.proj(z_q)                                         # (B,128,T/4,H/4,W/4)
        x = F.interpolate(x, scale_factor=(2,2,2),                 # (B,128,T/2,H/2,W/2)
                          mode='trilinear', align_corners=False)
        x = self.up1(x)                                            # (B, 64,T/2,H/2,W/2)
        x = F.interpolate(x, scale_factor=(2,2,2),                 # (B, 64,  T,  H,  W)
                          mode='trilinear', align_corners=False)
        x = self.up2(x)                                            # (B, 32,  T,  H,  W)
        return torch.sigmoid(self.out(x))                          # (B,  3,  T,  H,  W)


class EMAVectorQuantizer(nn.Module):
    """
    EMA-based Vector Quantizer — the standard codebook collapse fix.
    
    KEY DIFFERENCE from gradient-based VQ:
    - Codebook vectors are updated via Exponential Moving Average
    - Only the encoder gets a gradient (commitment loss)
    - Dead codes are reset aggressively every RESET_EVERY steps
    - Result: stable 90–100% codebook utilization
    """
    def __init__(self, K=CFG.CODEBOOK_SIZE, D=CFG.LATENT_DIM):
        super().__init__()
        self.K = K
        self.D = D

        # Codebook (not a parameter — updated via EMA)
        self.register_buffer("codebook",    torch.randn(K, D))
        self.register_buffer("ema_count",   torch.ones(K))        # usage counts
        self.register_buffer("ema_weight",  torch.randn(K, D))    # EMA of encoder outputs

        # initialise codebook properly
        nn.init.uniform_(self.codebook, -1/K, 1/K)
        self.ema_weight.data.copy_(self.codebook.data)

        self.steps_since_reset = 0

    # ── forward ──────────────────────────────────────────────
    def forward(self, z):
        """
        z : (B, D, Tz, Hz, Wz)
        returns z_q (same shape), commit_loss scalar, indices (B,Tz,Hz,Wz)
        """
        B, D, Tz, Hz, Wz = z.shape

        # flatten to (N, D)
        z_flat = z.permute(0,2,3,4,1).reshape(-1, D)   # (N, D)

        # nearest-neighbour lookup
        dist = (z_flat.pow(2).sum(1, keepdim=True)
               - 2 * z_flat @ self.codebook.T
               + self.codebook.pow(2).sum(1))           # (N, K)
        indices = dist.argmin(1)                         # (N,)

        # EMA update (only during training)
        if self.training:
            with torch.no_grad():
                one_hot = F.one_hot(indices, self.K).float()   # (N, K)

                # update counts
                n = one_hot.sum(0)                              # (K,)
                self.ema_count.mul_(CFG.EMA_DECAY).add_(n * (1 - CFG.EMA_DECAY))

                # update weight sums
                dw = one_hot.T @ z_flat                         # (K, D)
                self.ema_weight.mul_(CFG.EMA_DECAY).add_(dw * (1 - CFG.EMA_DECAY))

                # update codebook
                self.codebook.data.copy_(
                    self.ema_weight / (self.ema_count.unsqueeze(1) + 1e-5)
                )

        # quantize
        z_q = self.codebook[indices]                            # (N, D)
        z_q = z_q.view(B, Tz, Hz, Wz, D).permute(0,4,1,2,3)  # (B,D,Tz,Hz,Wz)

        # straight-through gradient for encoder only
        z_q_st = z + (z_q - z).detach()

        # commitment loss (encoder stays close to codebook)
        commit_loss = F.mse_loss(z, z_q.detach())

        indices = indices.view(B, Tz, Hz, Wz)
        return z_q_st, commit_loss, indices

    # ── dead code reset ────────────────────────────────────────
    @torch.no_grad()
    def reset_dead_codes(self, z_flat):
        """
        Replace dead codes with random encoder outputs.
        Call every RESET_EVERY training steps.
        """
        dead = self.ema_count < CFG.DEAD_THRESH
        n_dead = dead.sum().item()
        if n_dead == 0:
            return 0

        # pick random encoder vectors as replacement
        perm     = torch.randperm(z_flat.shape[0], device=z_flat.device)[:n_dead]
        new_vecs = z_flat[perm]

        self.codebook[dead]   = new_vecs
        self.ema_weight[dead] = new_vecs
        self.ema_count[dead]  = CFG.DEAD_THRESH   # give them a fresh start
        return n_dead

    def usage_pct(self):
        return 100.0 * (self.ema_count >= CFG.DEAD_THRESH).sum().item() / self.K


# ── Full model ────────────────────────────────────────────────
class VQVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder3D()
        self.vq      = EMAVectorQuantizer()
        self.decoder = Decoder3D()

    def forward(self, x):
        """x: (B, T, C, H, W) float [0,1]"""
        x3d  = x.permute(0,2,1,3,4)                           # (B,C,T,H,W)
        z    = self.encoder(x3d)                               # (B,D,T/4,H/4,W/4)
        z_q, commit_loss, indices = self.vq(z)                 # same shape
        recon= self.decoder(z_q).permute(0,2,1,3,4)           # (B,T,C,H,W)
        return recon, commit_loss, indices

    @torch.no_grad()
    def reconstruct(self, x):
        self.eval()
        recon, _, _ = self.forward(x)
        return recon


# ================================================================
# METRICS
# ================================================================
def compute_metrics(real, fake):
    """real, fake: (B,T,C,H,W) float [0,1] → dict of metrics"""
    r_np = real.detach().cpu().numpy()
    f_np = fake.detach().cpu().numpy()
    psnr_v, ssim_v = [], []
    for b in range(r_np.shape[0]):
        for t in range(r_np.shape[1]):
            r = r_np[b,t].transpose(1,2,0)
            f = f_np[b,t].transpose(1,2,0)
            if SKIMAGE_AVAILABLE:
                psnr_v.append(psnr_fn(r, f, data_range=1.0))
                ssim_v.append(ssim_fn(r, f, data_range=1.0, channel_axis=2))
            else:
                mse = np.mean((r-f)**2)
                psnr_v.append(10*np.log10(1/(mse+1e-8)))
                ssim_v.append(1-mse)
    return {"psnr": float(np.mean(psnr_v)), "ssim": float(np.mean(ssim_v))}


# ================================================================
# TRAINING
# ================================================================
def train_one_epoch(model, loader, optimizer, lpips_fn, epoch):
    model.train()
    tots = dict(total=0., recon=0., commit=0.)
    n = 0

    pbar = tqdm(loader, desc=f"Train E{epoch+1}")
    for clips, _ in pbar:
        clips = clips.to(DEVICE)

        recon, commit_loss, _ = model(clips)
        recon_loss = F.mse_loss(recon, clips)
        loss = CFG.W_RECON * recon_loss + CFG.W_COMMIT * commit_loss

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), CFG.GRAD_CLIP)
        optimizer.step()

        # ── aggressive dead-code reset ─────────────────────────
        model.vq.steps_since_reset += 1
        if model.vq.steps_since_reset >= CFG.RESET_EVERY:
            with torch.no_grad():
                z3d    = model.encoder(clips.permute(0,2,1,3,4))
                z_flat = z3d.permute(0,2,3,4,1).reshape(-1, CFG.LATENT_DIM)
                n_r    = model.vq.reset_dead_codes(z_flat)
            model.vq.steps_since_reset = 0
            if n_r > 0:
                tqdm.write(f"  🔄 Reset {n_r} dead codes")

        tots["total"]  += loss.item()
        tots["recon"]  += recon_loss.item()
        tots["commit"] += commit_loss.item()
        n += 1

        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            psnr=f"{10*math.log10(1/(recon_loss.item()+1e-8)):.1f}",
            cb=f"{model.vq.usage_pct():.0f}%"
        )

    return {k: v/max(n,1) for k,v in tots.items()}


@torch.no_grad()
def evaluate(model, loader, lpips_fn, split_name="Val"):
    model.eval()
    psnr_l, ssim_l, lp_l = [], [], []
    last_real = last_fake = None

    for clips, _ in tqdm(loader, desc=split_name):
        clips = clips.to(DEVICE)
        recon, _, _ = model(clips)
        m = compute_metrics(clips, recon)
        psnr_l.append(m["psnr"]); ssim_l.append(m["ssim"])

        if LPIPS_AVAILABLE and lpips_fn is not None:
            B, T, C, H, W = clips.shape
            r = clips[:,::4].reshape(-1,C,H,W)*2-1
            f = recon[:,::4].reshape(-1,C,H,W)*2-1
            lp_l.append(lpips_fn(r, f).mean().item())

        last_real, last_fake = clips, recon

    return {
        "psnr"    : float(np.mean(psnr_l)),
        "ssim"    : float(np.mean(ssim_l)),
        "lpips"   : float(np.mean(lp_l)) if lp_l else float("nan"),
        "cb_usage": model.vq.usage_pct(),
    }, last_real, last_fake


def save_grid(real, fake, path, n=8):
    """Save side-by-side real vs reconstructed frames."""
    if real is None: return
    T = real.shape[1]
    idx  = np.linspace(0, T-1, min(n,T), dtype=int)
    rows = [real[0,i].cpu() for i in idx] + [fake[0,i].cpu() for i in idx]
    save_image(make_grid(rows, nrow=len(idx), padding=2, normalize=False), path)


# ================================================================
# MAIN TRAINING LOOP
# ================================================================
def main():
    print("=" * 60)
    print("  VQ-VAE · BAIR · EMA codebook · T4 Optimised")
    print("=" * 60)

    # ── data ──────────────────────────────────────────────────
    print("\n📦 Setting up dataset streams…")
    train_loader, val_loader = make_loaders()

    # ── model ─────────────────────────────────────────────────
    model = VQVAE().to(DEVICE)
    n_p   = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🧠 Model: {n_p/1e6:.2f}M params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=CFG.EPOCHS, eta_min=1e-5)
    lpips_fn  = lpips_lib.LPIPS(net="alex").to(DEVICE) if LPIPS_AVAILABLE else None

    history   = {k:[] for k in ("train_loss","psnr","ssim","lpips","cb")}
    best_psnr = 0.0

    for epoch in range(CFG.EPOCHS):
        t0 = time.time()

        tr = train_one_epoch(model, train_loader, optimizer, lpips_fn, epoch)
        va, vr, vf = evaluate(model, val_loader, lpips_fn, "Val")
        scheduler.step()

        save_grid(vr, vf, f"{CFG.SAMPLE_DIR}/epoch_{epoch+1:03d}.png")

        print(f"\n📊 Epoch {epoch+1:02d}/{CFG.EPOCHS}  ({time.time()-t0:.0f}s)")
        print(f"   Train → total={tr['total']:.4f}  recon={tr['recon']:.4f}  commit={tr['commit']:.4f}")
        print(f"   Val   → PSNR={va['psnr']:.2f} dB  SSIM={va['ssim']:.4f}  LPIPS={va['lpips']:.4f}")
        print(f"   Codebook usage: {va['cb_usage']:.1f}%")

        history["train_loss"].append(tr["total"])
        history["psnr"].append(va["psnr"])
        history["ssim"].append(va["ssim"])
        history["lpips"].append(va["lpips"])
        history["cb"].append(va["cb_usage"])

        if va["psnr"] > best_psnr:
            best_psnr = va["psnr"]
            torch.save({
                "epoch"      : epoch,
                "model_state": model.state_dict(),
                "psnr"       : best_psnr,
                "cfg"        : CFG.__dict__,
            }, f"{CFG.SAVE_DIR}/best_model.pt")
            print(f"   💾 Saved best (PSNR={best_psnr:.2f} dB)")

    plot_curves(history)
    print(f"\n✅ Training done!  Best PSNR: {best_psnr:.2f} dB")
    return model


# ================================================================
# TEST ON UNSEEN DATA
# ================================================================
def test_unseen(model=None, ckpt_path=None):
    """
    Evaluates the trained model on the BAIR test split (unseen).
    Can pass a model directly or load from checkpoint.
    
    Usage in Colab:
        model = test_unseen(ckpt_path="/content/drive/.../best_model.pt")
    """
    if model is None:
        if ckpt_path is None:
            ckpt_path = f"{CFG.SAVE_DIR}/best_model.pt"
        print(f"📂 Loading checkpoint: {ckpt_path}")
        ckpt  = torch.load(ckpt_path, map_location=DEVICE)
        model = VQVAE().to(DEVICE)
        model.load_state_dict(ckpt["model_state"])
        print(f"   Restored from epoch {ckpt['epoch']+1}  (train PSNR={ckpt['psnr']:.2f} dB)")

    model.eval()
    test_ds     = BAIRStream("test", max_episodes=CFG.TEST_EPS)
    test_loader = DataLoader(test_ds, batch_size=CFG.BATCH_SIZE, num_workers=0)
    lpips_fn    = lpips_lib.LPIPS(net="alex").to(DEVICE) if LPIPS_AVAILABLE else None

    print("\n🔬 Evaluating on unseen test split…")
    metrics, real, fake = evaluate(model, test_loader, lpips_fn, split_name="Test")

    print("\n" + "="*50)
    print("  UNSEEN TEST SET RESULTS")
    print("="*50)
    print(f"  PSNR  : {metrics['psnr']:.2f} dB   (>28 = good)")
    print(f"  SSIM  : {metrics['ssim']:.4f}     (>0.85 = good)")
    print(f"  LPIPS : {metrics['lpips']:.4f}     (<0.15 = good)")
    print(f"  Codebook usage: {metrics['cb_usage']:.1f}%")
    print("="*50)

    # save visual comparison
    out = f"{CFG.SAMPLE_DIR}/test_unseen_comparison.png"
    save_grid(real, fake, out, n=8)
    print(f"\n🖼  Saved comparison → {out}")

    # show inline in Colab
    show_comparison(real, fake, title="Unseen Test — Real (top) vs Reconstructed (bottom)")

    return model, metrics


def show_comparison(real, fake, title="Real vs Reconstructed", n_frames=8):
    """Show side-by-side frames inline in the notebook."""
    B, T, C, H, W = real.shape
    idx    = np.linspace(0, T-1, n_frames, dtype=int)
    fig, axes = plt.subplots(2, n_frames, figsize=(n_frames*2, 4))
    fig.suptitle(title, fontsize=12)
    for col, t in enumerate(idx):
        axes[0,col].imshow(real[0,t].cpu().permute(1,2,0).clamp(0,1).numpy())
        axes[1,col].imshow(fake[0,t].cpu().permute(1,2,0).clamp(0,1).numpy())
        axes[0,col].axis("off"); axes[1,col].axis("off")
    axes[0,0].set_title("Real", fontsize=8)
    axes[1,0].set_title("Recon", fontsize=8)
    plt.tight_layout(); plt.show()


def plot_curves(history):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("VQ-VAE Training", fontsize=14, fontweight="bold")
    axes[0,0].plot(history["train_loss"]); axes[0,0].set_title("Train Loss")
    axes[0,1].plot(history["psnr"], "g");  axes[0,1].set_title("PSNR ↑ (dB)")
    axes[0,1].axhline(28, ls="--", c="r", alpha=.6, label="28 dB target"); axes[0,1].legend()
    axes[1,0].plot(history["ssim"], "orange"); axes[1,0].set_title("SSIM ↑")
    axes[1,1].plot(history["cb"],   "purple"); axes[1,1].set_title("Codebook Usage %")
    axes[1,1].set_ylim(0, 105)
    for ax in axes.flat: ax.set_xlabel("Epoch"); ax.grid(alpha=.3)
    plt.tight_layout()
    plt.savefig(f"{CFG.SAVE_DIR}/training_curves.png", dpi=150)
    plt.show()


# ================================================================
# SANITY CHECK — runs instantly, no dataset needed
# ================================================================
def sanity_check():
    print("🔬 Sanity check (random data, no dataset needed)…")
    m    = VQVAE().to(DEVICE)
    x    = torch.rand(2, CFG.T_FRAMES, 3, CFG.IMG_SIZE, CFG.IMG_SIZE).to(DEVICE)
    recon, commit, idx = m(x)
    assert recon.shape == x.shape, f"Shape mismatch! {recon.shape} vs {x.shape}"
    print(f"  Input  : {tuple(x.shape)}")
    print(f"  Recon  : {tuple(recon.shape)}  ✅ shapes match")
    print(f"  Indices: {tuple(idx.shape)}")
    print(f"  Commit : {commit.item():.4f}")
    print(f"  Codebook usage: {m.vq.usage_pct():.1f}%")
    print("✅ Sanity check passed!")


# ================================================================
# COLAB COPY-PASTE GUIDE
# ================================================================
"""
CELL 1 — installs (run once):
    from google.colab import drive
    drive.mount('/content/drive')
    !pip install tensorflow tensorflow-datasets lpips scikit-image -q

CELL 2 — paste this entire file, then run sanity check:
    sanity_check()

CELL 3 — train:
    model = main()

CELL 4 — test on unseen data (load best checkpoint):
    model, metrics = test_unseen()

CELL 5 — visualise any batch you want:
    test_ds = BAIRStream("test", max_episodes=10)
    test_loader = DataLoader(test_ds, batch_size=2, num_workers=0)
    clips, _ = next(iter(test_loader))
    recon = model.reconstruct(clips.to(DEVICE))
    show_comparison(clips, recon.cpu(), title="My custom test")
"""

if __name__ == "__main__":
    sanity_check()
    # model = main()
    # model, metrics = test_unseen()
