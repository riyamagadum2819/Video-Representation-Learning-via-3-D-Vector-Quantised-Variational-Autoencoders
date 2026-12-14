"""Train BAIR-VQVAE-Strong (RE-IMPLEMENTED from the paper's description; the original training script for
the released checkpoint was not in the project archive, so results are not guaranteed to match). Schedule per paper: 20 epochs x 500 steps, B=32, Adam 1e-4, reset every 100 steps."""
import argparse, torch
from torch.utils.data import DataLoader
from src.model import BAIRVQVAEStrong
from src.data import BAIRTFRecords, split_files
from src.metrics import psnr

p = argparse.ArgumentParser()
p.add_argument("--data", required=True); p.add_argument("--epochs", type=int, default=20)
p.add_argument("--steps", type=int, default=500); p.add_argument("--batch", type=int, default=32)
p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--reset-every", type=int, default=100)
p.add_argument("--out", default="checkpoints/best.pt")
a = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = BAIRVQVAEStrong().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)
scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
loader = DataLoader(BAIRTFRecords(split_files(a.data, "train")), batch_size=a.batch)
val = DataLoader(BAIRTFRecords(split_files(a.data, "val")), batch_size=a.batch)
best, step = 0.0, 0
for ep in range(a.epochs):
    model.train(); it = iter(loader)
    for _ in range(a.steps):
        try: x = next(it).to(dev)
        except StopIteration: it = iter(loader); x = next(it).to(dev)
        with torch.autocast(dev, enabled=dev == "cuda"):
            xh, vq, _, ppl = model(x)
            loss = torch.mean((x - xh) ** 2) + vq
        opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        step += 1
        if step % a.reset_every == 0: model.vq.reset_dead_codes()
    model.eval(); scores = []
    with torch.no_grad():
        for i, x in enumerate(val):
            if i == 50: break
            scores.append(psnr(x.to(dev), model(x.to(dev))[0]).item())
    v = sum(scores) / len(scores)
    print(f"epoch {ep+1}: loss {loss.item():.2e} val PSNR {v:.2f} dB perplexity {ppl.item():.1f}")
    if v > best:
        best = v; torch.save(model.state_dict(), a.out)
