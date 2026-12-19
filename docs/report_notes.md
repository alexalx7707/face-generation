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
