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
- **Reproducibility caveat (found while testing):** same code + same seed run twice on the GPU gives
  identical step 1 but different numbers from step 2 on (e.g. loss_G at step 40: 7.6 vs 20.5).
  Cause: non-deterministic cuDNN/cuBLAS kernels; GAN training amplifies tiny differences. Seeds fix
  initial weights, noise and data order, not bit-exact results. Mention in §5 / limitations.
  Also shows how chaotic DCGAN is: in one run D dominated early (D_fake 0.000), in the other not.

## Phase 3 – WGAN-GP  → Report §2, §3, §5

- **Method:** Gulrajani et al. 2017 [17]. Critic outputs an unbounded score; critic loss
  `mean(C(fake)) − mean(C(real)) + λ·GP`, generator loss `−mean(C(fake))`.
  GP = mean((‖∇ₓ̂ C(x̂)‖₂ − 1)²) at x̂ = ε·real + (1−ε)·fake, ε ~ U[0,1] per image, λ = 10.
- **Implementation:** same `train_gan.py`, `--loss wgan-gp`. Same Generator; critic = same
  Discriminator with `use_batchnorm=False` (GP is per-sample, BatchNorm couples samples) and
  conv biases on. No sigmoid. Each batch = one critic step; generator updated every
  n_critic = 5 batches (so 316 G updates per epoch vs 1,582 for DCGAN).
- **Hyperparameters (WGAN-GP paper):** Adam lr 1e-4, β₁ 0, β₂ 0.9; n_critic 5; λ 10; batch 128; seed 0.
- **Speed:** ~840 img/s locally, same per batch as DCGAN → ≈ 3.9 min per epoch.
- **1-epoch test (`outputs/smoke-test-wgan-1ep`):** faces emerging, varied, still noisy.
  Critic loss rises steadily −102 → −24 → −20 → −13 → −11 (steps 100/400/800/1200/1580), GP falls
  4.0 → 0.18. The loss tracks progress, unlike DCGAN's. Raw critic scores drift (both ≈ 120–130
  at the end); only the real−fake gap is meaningful (≈ 13 at end of epoch 1).
- **Log columns for WGAN-GP:** D_real / D_fake = mean raw critic score; gp = gradient penalty;
  loss_G only on generator steps.
- **Full run (`outputs/wgan-gp`):** 20 epochs, 31,640 critic steps / 6,328 generator updates,
  **77.7 min** on the RTX 2050 (≈ 3.9 min/epoch).

  | epoch | loss_D (mean) | real−fake gap | GP | loss_G (mean) |
  |---|---|---|---|---|
  | 1 | −27.8 | 39.0 | 1.12 | −48.8 |
  | 2 | −7.9 | 9.1 | 0.12 | −159.9 |
  | 5 | −5.4 | 6.0 | 0.06 | −24.3 |
  | 10 | −4.6 | 5.1 | 0.05 | 0.7 |
  | 15 | −3.7 | 4.0 | 0.03 | 2.6 |
  | 20 | −3.2 | 3.4 | 0.03 | 1.4 |

  - The critic's real−fake gap (≈ the estimated Wasserstein distance) **shrinks monotonically
    every epoch** (39 → 3.4): the loss is a usable progress signal, unlike DCGAN's plateau.
  - No spikes after epoch 1 (DCGAN's loss_G peaked at 29.5 in epoch 1 and 7–10 later).
  - loss_G itself is not meaningful in absolute terms (critic scores drift by an arbitrary offset).
  - GP stays small (≈ 0.03–0.06) → the critic respects the 1-Lipschitz constraint.
- **Samples:**
  - Final (`samples/step_031640.png`): varied faces (gender, age, skin tone, hair, glasses,
    pose, backgrounds); sharper and more diverse than DCGAN's final grid; some warped faces remain.
  - Equal wall-clock time vs DCGAN (~20 min; WGAN-GP `step_008000.png` vs DCGAN `step_007910.png`):
    WGAN-GP is clearly blurrier/noisier — it has had only 1,600 generator updates vs 7,910.
    Trade-off: WGAN-GP is slower to converge per minute but more stable and keeps improving.
  - No mode collapse in the checked grids (step 8,000 and final); other checkpoints not yet reviewed.

## Phase 4 – Evaluation  → Report §2 (FID), §3, §5

- **Metric:** FID (Heusel et al. 2017). Pretrained Inception-v3 (torchmetrics 1.9.0 /
  torch-fidelity 0.4.0 weights, 2048-d pool features; 64×64 images upsampled internally to 299).
  Fréchet distance between Gaussians fitted to real vs generated features. Lower = better.
- **Implementation:** `src/evaluate.py` (`python -m src.evaluate`). Real reference = 10,000
  random **train-split** faces; each model = 10,000 generated faces; images as [0,1] floats.
  Real statistics computed once and reused. Seed 0. ≈ 4.5 min for all three on the RTX 2050.
- **Lower bound:** FID between two *real* sets (train vs 10,000 test-split faces) = best
  achievable score with these settings.
- **FID is biased upward for small sets**: with 500 images the scores were 33 / 82 / 80
  (real / DCGAN / WGAN-GP) — never compare FIDs computed on different set sizes.
- **Numbers are not comparable to published FIDs** (different resolution, sample count, crop).

  | model | training | FID seed 0 | FID seed 1 | mean |
  |---|---|---|---|---|
  | real faces (test split) | — | 2.64 | 2.71 | 2.68 |
  | DCGAN | 5 epochs, 19.6 min | 53.44 | 52.23 | 52.8 |
  | WGAN-GP | 20 epochs, 77.7 min | 53.91 | 52.93 | 53.4 |
  | **WGAN-GP** | **50 epochs, 197.6 min** (77.7 + 119.9) | **30.23** | **29.53** | **29.9** |

  (seed changes the real reference sample, the test sample and the generator noise;
  `outputs/figures/fid.csv` = seed 0, `fid_seed1.csv` = seed 1)
- **Seed variation:** FID moves by ≈ 1.0–1.2 between seeds for the same model, while the
  DCGAN–WGAN-GP gap is only 0.5–0.7 (DCGAN marginally lower both times) → a **tie**.
- **Interpretation:** at 20 epochs (≈ equal FID to DCGAN's 5) WGAN-GP's advantage was only
  training *stability* (smooth, monotone loss, no spikes, no collapse in the grids checked);
  it needed 4× the time to match DCGAN. Because its loss kept falling, training was continued:
  at 50 epochs FID drops to **29.9 (−44%)**, far beyond the seed noise (≈ 1). The meaningful
  progress signal is what made the decision to train longer possible. Caveat: DCGAN was not
  trained longer, so "DCGAN with more epochs" was not tested (time limit) — the comparison is
  WGAN-GP's stable, still-improving loss vs DCGAN's uninformative one, not a matched-budget race.
- **Figure:** `outputs/figures/losses.png` — left: DCGAN BCE losses (raw spikes up to ~30 in
  epoch 1, then flat ≈ 2.8 while images keep improving); right: WGAN-GP critic gap (log scale),
  decreasing steadily over all 20 epochs.
- **Continued training (`outputs/wgan-gp-50`):** WGAN-GP's critic gap was still falling at
  epoch 20, so training was continued for 30 more epochs (to 50) with `--resume-from wgan-gp`.
  Weights loaded from the 20-epoch run; **Adam state was not saved in that run, so the optimizer
  restarted from zero at epoch 21** (runs now save `opt_G.pt`/`opt_D.pt`). Check: the first grid
  of the resumed run is pixel-identical to the 20-epoch final grid.
  - 30 epochs / 47,460 critic steps / 9,492 generator updates in 119.9 min (total 50 epochs,
    15,820 G updates, 197.6 min).
  - Critic gap kept falling smoothly: 3.36 (ep 21) → 3.08 (25) → 2.82 (30) → 2.60 (35) → 2.44 (40)
    → 2.32 (45) → 2.22 (50); GP ≈ 0.01–0.03. No spikes after the optimizer restart.
  - Final grid (`samples/step_079100.png`): sharper eyes, teeth and hair than at 20 epochs;
    fewer warped faces, some remain.
  - FID 29.9 (see table above).
  - Note: `outputs/figures/losses.png` still plots only the first 20 WGAN-GP epochs.

## Phase 5 – Extension 1: latent interpolation  → Report §2, §3, §5

- **Method:** pick two latent vectors z_A, z_B ~ N(0, I) (100-d); generate faces for 10
  evenly spaced points between them. Two paths:
  - lerp: (1−t)·z_A + t·z_B (straight line)
  - slerp: rotate from z_A towards z_B on the sphere (White 2016, "Sampling generative networks").
  Motivation for slerp: random 100-d Gaussian vectors have length ≈ √100 = 10; the straight
  line's midpoint is shorter, i.e. a region the generator rarely saw in training.
- **Implementation:** `src/interpolate.py` (`python -m src.interpolate --run <run>`), ~70 lines,
  8 pairs × 10 steps, seed 0, runs in seconds. Output:
  `outputs/figures/interpolation_{lerp,slerp}_<run>.png`.
- **Measured vector length along the path (mean over 8 pairs):**
  - lerp: 9.6 → **6.8** at the midpoint → 9.8
  - slerp: 9.6 → 9.7 → 9.8 (constant)
- **Results (20-epoch WGAN-GP):**
  - Every intermediate frame is a plausible face and transitions are smooth: glasses fade in,
    a blonde woman turns into a dark-haired man, a smile fades, background colour shifts.
    → the generator learned a continuous face space, not memorised training images.
  - lerp vs slerp: visually very similar; lerp's middle frames look slightly lower-contrast /
    more "average" (visual judgement only, not measured).
  - Re-run on the 50-epoch generator (`interpolation_{lerp,slerp}_wgan-gp-50.png`, same seed so
    the same pairs): same smooth transitions, crisper frames (e.g. sunglasses fading in, row 2).
    Use the 50-epoch figures in the report.

## Phase 6 – Extension 2: smile arithmetic  → Report §2, §3, §5

- **Method:** attribute vector = mean(z | smiling) − mean(z | not smiling) (as in the DCGAN
  paper's vector arithmetic, Radford et al. 2015). Generated faces have no labels, so a smile
  classifier trained on real CelebA labels sorts them.
- **Classifier (`src/train_classifier.py`):** the DCGAN Discriminator architecture (with
  BatchNorm), 1 output logit, BCE, trained on the train split's `Smiling` label (162,770 faces).
  Adam lr 2e-4, β (0.5, 0.999), batch 128, 2 epochs, seed 0, 3.2 min (sharing the GPU).
  **Test-split accuracy: 90.8% after epoch 1, 90.6% after epoch 2** (19,500 test faces;
  the loader drops the last partial batch). Majority-class baseline (always "not smiling") ≈ 52% (48.2% of all CelebA faces smile).
- **Arithmetic (`src/smile_arithmetic.py --run wgan-gp`):** 10,000 generated faces; kept the
  confident ones (p > 0.9: 4,108 smiling; p < 0.1: 3,021 not smiling); direction length 2.03
  (vs ≈ 10 for a random z). Applied as z + α·direction to 8 new faces, α ∈ {−1 … +2}.
- **Measured effect** (1,000 new faces, share classified smiling, p > 0.5):

  | α | −1 | −0.5 | 0 | +0.5 | +1 | +1.5 | +2 |
  |---|---|---|---|---|---|---|---|
  | smiling | 4.2% | 21.4% | 53.2% | 87.6% | 98.1% | 100% | 100% |

- **Visual (`outputs/figures/smile_wgan-gp.png`):** identity is mostly kept while the mouth
  opens into a toothy smile and cheeks rise; at α = −1 smiles disappear.
- **Limitations (for the report):**
  - *Entanglement:* at large α other attributes drift too — some faces get lighter/warmer,
    one male face looks more feminine at α = +2 (in CelebA, smiling correlates with other
    attributes such as gender, so the averaged direction carries some of them).
  - *Circular evaluation:* the same classifier both defines the direction and measures the
    effect; and it was trained on real faces but applied to generated ones (~91% accurate on real).
- **Re-run on the 50-epoch generator (`smile_wgan-gp-50.png/.json`):** 4,032 smiling / 3,367
  not smiling of 10,000; direction length 1.99. Share smiling by α: −1 3.5%, −0.5 18.3%,
  0 51.5%, +0.5 86.3%, +1 97.9%, +1.5 99.9%, +2 100%. Faces are cleaner; same entanglement
  (colour/lighting shifts at large α). Use the 50-epoch figures in the report.

## Phase 7 – Extension 3: DDPM  → Report §2, §3, §5

- **Method:** Ho et al. 2020 [18]. T = 1000, linear β 1e-4 → 0.02; ε-prediction with MSE loss
  (the paper's simplified objective); sampling = Algorithm 2 with σ²_t = β_t.
- **Implementation:** `src/ddpm.py` (U-Net + schedule + sampler), `src/train_ddpm.py`
  (time-budgeted training, samples/checkpoints every 30 min), `src/sample_ddpm.py` (generate
  faces for FID, timed), `notebooks/kaggle_ddpm.ipynb` (test/full modes on Kaggle).
  U-Net: channels (64, 128, 128, 128), one residual block per resolution, GroupNorm, SiLU,
  sinusoidal step embedding, 64→32→16→8 and back with skip connections; **4.2 M weights**.
  Simplifications vs paper: 1 res-block per level (paper 2), no self-attention, no EMA.
  Adam lr 2e-4, batch 64, 64×64, seed 0.
- **Speed (measured):**

  | | RTX 2050 laptop | Kaggle Tesla T4 |
  |---|---|---|
  | training | 1.66 steps/s (106 img/s) | 3.50 steps/s (224 img/s) |
  | peak GPU memory (batch 64) | 2.54 GB | 2.88 GB |
  | sampling, 1000 steps | 2.92 s/face (batch 64) | 1.80 s/face (batch 250); 64-face grid 92 s |
  | cache build (64×64) | 5.6 min (8 workers) | 5.4 min (4 workers) |

  For comparison, the GAN generator makes a face in one pass (thousands per second).
  10,000 DDPM faces would take ≈ 5 h on the T4 → DDPM FID computed on 2,000 faces (≈ 1 h),
  and all models re-measured at 2,000 for a like-for-like comparison.
- **Kaggle test run (MODE=test):** 5-min budget → 1,050 steps, loss 0.087 → ≈ 0.02–0.03.
  Whole notebook 23.4 min (clone + linking inputs ≈ 3.5 min, cache 5.4, train 6.7, 256 faces 7.7).
- **Full run (MODE=full, TRAIN_HOURS=9):** Kaggle T4, 9 h budget → 101,310 steps (~32 epochs).
  Output downloaded with the Kaggle CLI (new access_token) into `outputs/ddpm-64/` (+ `kaggle.log`, no errors).
  - Loss: 1.15 at step 1 → 30-min averages 0.025 (0.5 h), 0.019 (1 h), 0.017 (2–4 h), 0.016 (6–9 h);
    max single batch after step 1000: 0.052. No spikes.
  - Early grids (~2 h, step 11,958): many single-colour / tinted samples (colour drift, no EMA);
    gone by the end. Final grid: varied, good faces; a few washed-out / near-blank ones.
  - Sampling 2,000 faces: 62.9 min (1.887 s/face) on the T4.
- **FID on 2,000 images** (`python -m src.evaluate --n 2000 ...`, DDPM read from `generated_2000.npy`;
  `outputs/figures/fid_2000_seed{0,1}.csv`):

  | Model | seed 0 | seed 1 | mean |
  |---|---|---|---|
  | real test | 11.66 | 11.58 | 11.6 |
  | DCGAN 5 ep | 61.53 | 60.81 | 61.2 |
  | WGAN-GP 20 ep | 61.37 | 61.01 | 61.2 |
  | WGAN-GP 50 ep | 38.85 | 37.80 | 38.3 |
  | **DDPM 9 h** | **31.88** | **30.55** | **31.2** |

  Same GAN ranking as at 10k; DDPM best by ~7 points. DDPM faces fixed across seeds (only real set varies).
  Not equal compute: DDPM 9 h on T4 vs WGAN-GP 3.3 h on RTX 2050.
