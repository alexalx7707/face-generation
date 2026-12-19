# Report notes

Running notes per phase, turned into the final report at the end.
Each entry: what was done, why, exact settings, results, problems, figure paths.

---

## Phase 0 – Environment  → Report §3 (Software Design)

- **Framework:** PyTorch instead of TensorFlow (the starting-point tutorial [55] uses TF).
  Reason: TensorFlow ≥ 2.11 has no GPU support on native Windows; PyTorch does.
  Most WGAN-GP / DDPM reference implementations are also PyTorch.
  → Porting the TF DCGAN tutorial to PyTorch is one of the author's contributions.
- **Local machine:** NVIDIA GeForce RTX 2050 (4 GB), driver 621.47 (CUDA 13.5), Windows 11.
- **Training:** Kaggle Notebooks (free T4 / P100, 16 GB) for full runs; local GPU for quick tests.
- **Versions:** Python 3.14.3, torch 2.16.0+cu135, torchvision 0.29.2,
  pandas 3.1.2, matplotlib 3.11.2.
- GPU sanity check (`check_gpu.py`): 4000×4000 matrix multiply, CPU 0.453 s vs GPU 0.038 s (~12×).

## Phase 1 – Data  → Report §4 (Dataset), §3

- **Dataset:** CelebA [25], Kaggle `jessicali9530/celeba-dataset` (1.43 GB zip).
  202,599 aligned and cropped celebrity face images, 178×218 px, JPEG.
  40 binary attributes per image (`list_attr_celeba.csv`, 1 = yes / −1 = no).
  Official split (`list_eval_partition.csv`): train 162,770 / valid 19,867 / test 19,962.
- **Preprocessing** (`src/data.py`, `get_transform`):
  1. Centre crop 140×140 – keeps the face, drops most background/shoulders.
  2. Resize to 64×64 – standard DCGAN/WGAN-GP resolution; fits a 4 GB GPU.
  3. ToTensor → 3×64×64 floats in [0, 1].
  4. Normalize(mean 0.5, std 0.5) → [−1, 1], matching the generator's tanh output.
- **Which images:** GANs/DDPM train on all 202,599 images (unconditional generation,
  nothing to evaluate on a held-out set). The official split is used for the smile classifier.
- **Attribute frequencies (bias, for §4 / limitations):**
  Smiling 48.2 %, Male 41.7 %, Young 77.4 %, Eyeglasses 6.5 %, Pale_Skin 4.3 %, Wearing_Hat 4.8 %.
  → Mostly young celebrities, more women than men; Smiling is nearly balanced, which suits the
  smile-arithmetic extension. Rare attributes (glasses, hats) will likely be under-represented
  in generated faces.
- **Loading speed (local, Windows, JPEG decoding):** 168 img/s with 0 workers, 224 img/s with 4.
  Too slow for training (≈ 15 min per epoch just reading files).
- **Fix – pre-decoded cache** (`src/build_cache.py`): crop + resize every image once and store
  all of them as raw bytes in one uint8 array, `data/celeba/celeba_64_crop140.npy`
  (202,599 × 3 × 64 × 64 = 2.49 GB). One-off cost: 338 s (701 img/s with 8 workers).
  `CelebA(cached=True)` memory-maps the file and converts 0..255 → −1..1.
  Verified identical to the JPEG pipeline (max abs difference 0 over 202 random images).
  Loading speed: **17,309 img/s** with 0 workers (≈ 77× faster), 32,121 img/s with 4.
  → Training uses `cached=True, num_workers=0` (simplest, and faster than the GPU needs).
- **Figures:** `outputs/figures/preprocessing.png`, `real_batch.png`, `attribute_frequency.png`.
- **Code:** `src/data.py` (CelebA Dataset, get_dataloader), `notebooks/01_data.ipynb`.

## Phase 2 – DCGAN baseline  → Report §2 (Methodology), §3, §5

- **Starting point vs. what we built:** the TF tutorial [55] trains a DCGAN on 28×28 grayscale
  MNIST digits. Adapted to: PyTorch, 64×64 RGB faces, the full DCGAN architecture of
  Radford et al. (2015) (5-layer G and D). → author's contribution for §3.
- **Architecture** (`src/models.py`):
  - Generator (3,576,704 params): z ∈ R¹⁰⁰ → ConvTranspose blocks
    100×1×1 → 512×4×4 → 256×8×8 → 128×16×16 → 64×32×32 → 3×64×64, BatchNorm + ReLU, tanh output.
  - Discriminator (2,765,633 params): mirror with strided Conv blocks
    3×64×64 → 64×32×32 → 128×16×16 → 256×8×8 → 512×4×4 → 1, BatchNorm (not on first layer) + LeakyReLU(0.2).
    Outputs a raw logit; sigmoid is inside `BCEWithLogitsLoss`.
  - Same Generator is reused for WGAN-GP (fair comparison); only the discriminator's BatchNorm is switched off there.
- **Training** (`src/train_gan.py`): per batch, D step (BCE: real→1, fake→0, fakes detached),
  then G step (BCE: D(fake)→1, non-saturating loss). Fresh noise each step; fixed 64 noise
  vectors for the sample grids.
- **Hyperparameters (DCGAN paper):** Adam lr 2e-4, β₁ 0.5, β₂ 0.999; batch 128; weights N(0, 0.02),
  BatchNorm γ ~ N(1, 0.02); z dim 100; seed 0. Saved per run in `outputs/<run>/config.json`.
- **Logged per step** (`losses.csv`): loss_D, loss_G, D_real / D_fake = mean D probability on real / fake.
- **Smoke test** (10k images, 2 epochs, 156 steps, 24 s, local RTX 2050, ~780 img/s):
  blurry face-like blobs already at step 156 – pipeline works.
  Classic instability visible immediately: D wins early (D_fake ≈ 0.000, loss_G 20–30 around
  steps 30–70), then G recovers (loss_G ≈ 5–8). Useful for the DCGAN vs WGAN-GP discussion.
- **Speed estimate (local):** ~780–830 img/s → ≈ 4 min per full epoch (202,599 images).
- **Full run `outputs/dcgan`** (5 epochs, 7,910 steps, all 202,599 images, local RTX 2050): **19.6 min** (~3.9 min/epoch).
  Per-epoch means:

  | epoch | loss_D | loss_G | D_real | D_fake | max loss_G |
  |---|---|---|---|---|---|
  | 1 | 0.671 | 5.547 | 0.796 | 0.202 | 29.5 |
  | 2 | 0.629 | 3.848 | 0.792 | 0.206 | 10.5 |
  | 3 | 0.723 | 2.897 | 0.758 | 0.240 | 8.2 |
  | 4 | 0.723 | 2.812 | 0.756 | 0.243 | 7.5 |
  | 5 | 0.689 | 2.876 | 0.769 | 0.230 | 7.8 |

  - Final samples (`samples/step_007910.png`): clearly recognisable, varied faces (gender, hair,
    skin tone, pose, a few glasses); typical artefacts: distorted/asymmetric faces, smeared
    backgrounds, some broken eyes/mouths.
  - Step 1500 (`samples/step_001500.png`): many faces share the same glasses-like dark eye region
    and noisy texture – a hint of partial mode collapse early on, which later disappeared.
  - Losses settle after epoch 3 but say nothing about image quality (loss_G stays ≈ 2.8–2.9 while
    the images keep improving) → motivates WGAN-GP and FID.
