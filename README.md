# BAIR-VQVAE-Strong

**Video Representation Learning via 3-D Vector-Quantised Variational Autoencoders: A Study on the BAIR Robot Pushing Dataset**
Shreya Vasanad, Riya A Magadum, Nakul Singh, Rohit Yandigeri, Uday Kulkarni, Narayan D G — KLE Technological University, Hubballi (HPCAI 2026, Paper 117)

A 3-D convolutional VQ-VAE that is **temporally lossless**: space is downsampled 4×4 but all 30 frames are kept, so each frame has its own 16×16 grid of discrete code indices.

![Reconstructions](figures/test_reconstruction_crop.png)
*Ground truth, reconstruction and 4×-amplified error for held-out BAIR sequences.*

## Results (256-clip held-out test split)

| Metric | Value |
|---|---|
| PSNR (frame t=8) | 34.29 ± 0.89 dB |
| SSIM (frame t=8) | 0.9849 ± 0.0023 |
| MSE (all 30 frames) | 4.36 × 10⁻⁴ |
| Compression / rate | 38.4× / 0.625 bpp |
| Codebook | 0 / 1,024 dead codes; 51 codes = 50% and 214 codes = 90% of assignments; usage-based perplexity 215.2 |
| Per-frame PSNR | flat 34.2–34.4 dB on frames 3–26; 29.9 dB at t=0 and 30.2 dB at t=29 |

Numbers come from `results/test_metrics.json`, `results/test_summary.txt` and `results/best_model.pt`. These are **reconstruction-only** results: no baselines, ablations, multiple seeds or downstream-control evaluation (paper, Sec. 6).

## Repository layout
```
src/model.py        3-D VQ-VAE (loads results/best_model.pt with strict=True)
src/data.py         BAIR softmotion30_44k TFRecord loader + split helper
src/metrics.py      PSNR, SSIM, rate analysis (Eq. 12)
evaluate.py         test metrics, per-frame PSNR, perplexity from the checkpoint
train.py            training loop re-implemented from the paper (see note below)
make_figures.py     regenerates figures/ from results/
results/            best_model.pt, history.json, test_metrics.json, codebook usage/embeddings, split_info.json
figures/            codebook, per-frame and reconstruction figures
paper/              PDF + LaTeX source
original_code/      original Colab notebook and scripts (earlier / exploratory pipelines, see below)
```

## Usage
```bash
pip install -r requirements.txt
# Download BAIR softmotion30_44k (Ebert et al., 2017) so that <root>/train/*.tfrecords and <root>/test/*.tfrecords exist
python evaluate.py --data <root>            # evaluates results/best_model.pt on the 256 test clips
python make_figures.py                      # no GPU or dataset needed
```

## Notes on provenance
- `original_code/` holds your notebook and Colab scripts. They define **different** configurations (16-frame clips, K=256/512, 4× temporal downsampling, ConvLSTM predictor) and do not match the released checkpoint (30 frames, K=1,024, d=128, no temporal compression).
- `src/model.py` was therefore rebuilt from the paper's equations and the checkpoint's tensor shapes; it loads the checkpoint with `strict=True`, and the parameter budget (3,214,403 including BatchNorm statistics and the usage buffer) matches Table 3 exactly.
- `train.py` is likewise re-implemented from the paper. It has not been run, so it may not reproduce the released checkpoint.
- The checkpoint does not reveal the encoder's temporal padding. `--temporal-pad same` (default) keeps 30 latent frames as the paper states; `symmetric` gives 28. Confirm with the original code.

## Known issues
- **Two perplexity measures.** 215.2 is computed from the EMA usage buffer in the final checkpoint; the per-batch perplexity logged during training (`results/history.json`, Fig. 2c) ends near 909.
- **Temporal padding** of the encoder is not recoverable from the checkpoint (see above).
- `train.py` and `src/model.py` are reconstructions; `evaluate.py` and `results/` are the authoritative record of the reported numbers.

## License
MIT (see `LICENSE`); the BAIR dataset has its own terms.

## Citation
```bibtex
@inproceedings{vasanad2026bairvqvae,
  title  = {Video Representation Learning via 3-D Vector-Quantised Variational Autoencoders: A Study on the BAIR Robot Pushing Dataset},
  author = {Vasanad, Shreya and Magadum, Riya A and Singh, Nakul and Yandigeri, Rohit and Kulkarni, Uday and Narayan, D G},
  booktitle = {HPCAI 2026},
  year   = {2026}
}
```
