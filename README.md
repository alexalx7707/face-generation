# Human Face Generation with WGAN-GP

Deep Learning course project: generate new 64×64 face images with a **WGAN-GP**, compared with a
**DCGAN** baseline and a simple **DDPM** (diffusion model), trained on **CelebA**.
Extensions: latent-space interpolation and smile arithmetic.

- Report: [`docs/report.md`](docs/report.md)
- Kaggle notebook (DDPM training): https://www.kaggle.com/code/alexandrupatroi1/face-gen-ddpm-training

![Samples](docs/figures/samples_comparison.png)

## Results

| Model | Training | FID ↓ (10,000 images, mean of 2 seeds) |
|---|---|---|
| Real test faces (best achievable) | — | 2.7 |
| DCGAN | 5 epochs, 20 min (RTX 2050) | 52.8 |
| WGAN-GP | 20 epochs, 78 min | 53.4 |
| WGAN-GP | 50 epochs, 198 min | **29.9** |
| DDPM | 9 h (Kaggle T4) | best of all models on 2,000 images: 31.2 vs 38.3 for WGAN-GP-50 (see report, Table 6) |

## Project structure

```
src/
  data.py               CelebA dataset, preprocessing, data loader
  build_cache.py        one-off: decode all images to a 64x64 array (fast loading)
  models.py             DCGAN generator and discriminator (also the WGAN-GP critic)
  train_gan.py          training: --loss dcgan | wgan-gp, --resume-from
  evaluate.py           FID scores
  interpolate.py        extension 1: lerp / slerp interpolation
  train_classifier.py   smile classifier (for extension 2)
  smile_arithmetic.py   extension 2: smile direction in latent space
  ddpm.py               extension 3: U-Net, noise schedule, sampling
  train_ddpm.py         DDPM training with a time budget
  sample_ddpm.py        DDPM generation for FID
  figures.py            report figures from the saved logs
notebooks/
  01_data.ipynb         dataset exploration
  kaggle_ddpm.ipynb     DDPM training on Kaggle (test / full mode)
docs/
  report.md, report_notes.md, figures/
```

Every run writes to `outputs/<run-name>/`: `config.json` (all settings and versions),
`losses.csv`, `samples/` (grids from fixed noise) and the weights.
`data/` and `outputs/` are not in Git.

## Reproducing the results

All commands run from the repository root. Times are for an RTX 2050 laptop GPU (4 GB).

**1. Environment**

```
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu135
pip install -r requirements.txt
```

**2. Data** – CelebA from Kaggle (1.43 GB; needs a Kaggle API token in `~/.kaggle/kaggle.json`):

```
kaggle datasets download jessicali9530/celeba-dataset -p data/celeba --unzip
python -m src.build_cache                          # ~6 min, 2.5 GB
```

**3. GANs**

```
python -m src.train_gan --loss dcgan --epochs 5 --run-name dcgan              # ~20 min
python -m src.train_gan --loss wgan-gp --epochs 20 --run-name wgan-gp         # ~78 min
python -m src.train_gan --loss wgan-gp --resume-from wgan-gp --epochs 30 --run-name wgan-gp-50   # ~2 h
python -m src.evaluate --runs dcgan wgan-gp wgan-gp-50 --seed 0               # ~6 min
python -m src.evaluate --n 2000 --runs dcgan wgan-gp wgan-gp-50 ddpm-64 --out fid_2000.csv   # after step 5
```

**4. Extensions**

```
python -m src.interpolate --run wgan-gp-50
python -m src.train_classifier                    # ~3 min, ~91% test accuracy
python -m src.smile_arithmetic --run wgan-gp-50
```

**5. DDPM** – on Kaggle: import `notebooks/kaggle_ddpm.ipynb`, add the dataset
`jessicali9530/celeba-dataset`, enable GPU and Internet, set `MODE = "full"`, and
*Save & Run All*. Download the output folder `outputs/ddpm-64/` into `outputs/`.
Locally (slow on a small GPU): `python -m src.train_ddpm --image-size 64 --hours 9 --run-name ddpm-64`.

**6. Figures**

```
python -m src.figures
```

Seeds are fixed (0), but GPU kernels are not fully deterministic, so numbers match within
the seed-to-seed variation reported in the report (about ±1 FID), not exactly.

## References

The starting point was the TensorFlow DCGAN tutorial (https://www.tensorflow.org/tutorials/generative/dcgan),
re-implemented in PyTorch. Methods: DCGAN (Radford et al., 2016), WGAN-GP (Gulrajani et al., 2017),
DDPM (Ho et al., 2020), FID (Heusel et al., 2017). Dataset: CelebA (Liu et al., 2015),
Kaggle mirror by Jessica Li. Full list in the report.
