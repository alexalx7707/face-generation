# Human Face Generation with WGAN-GP: Training Stability, Latent-Space Editing and a Diffusion Baseline

**Author:** Alexandru Patroi · **Course:** Deep Learning\
**Code:** https://github.com/alexalx7707/face-generation · **Kaggle notebook:** https://www.kaggle.com/code/alexandrupatroi1/face-gen-ddpm-training

---

## 1. Introduction

The goal of this project is to **generate realistic images of human faces that do not exist**:
the model is shown a large collection of real face photographs and must learn to produce new ones
that look as if they came from the same collection. This is *unconditional image generation*,
one of the central problems of generative deep learning. Beyond being a benchmark for generative
models, it has practical uses: synthetic training data that does not expose real people,
data augmentation, image editing, and the study of what a network has learned about the visual
structure of faces.

The problem is hard for several reasons. A 64×64 colour image has 12,288 pixel values, and
realistic faces occupy a tiny, highly structured part of that space: eyes must be symmetric,
lighting consistent, skin smooth, and all of it must stay varied (age, gender, pose, hair, skin
tone). There is no single "correct output" to compare against, so even *measuring* success
is non-trivial. Finally, the most successful family of models for this task, Generative
Adversarial Networks (GANs) [1], is notoriously **unstable to train**: the two competing networks
can oscillate, one can overpower the other, or the generator can collapse to a few faces
(*mode collapse*).

Deep learning is the natural tool here because the distribution of faces cannot be written down
by hand; it must be learned from data, and convolutional networks are well suited to the local,
hierarchical structure of images. GANs [1] and their convolutional variant DCGAN [2] were the
first models to produce convincing faces; the Wasserstein GAN with gradient penalty (WGAN-GP) [3]
was proposed specifically to fix their training instability; and Denoising Diffusion
Probabilistic Models (DDPM) [4] are a more recent alternative that avoids adversarial training
altogether.

Following the project specification, this work:

1. implements **WGAN-GP** [3] on the **CelebA** dataset [5, 6] at 64×64 resolution, starting from
   the TensorFlow DCGAN tutorial [7], and compares it with a **DCGAN** [2] baseline that shares
   the same generator;
2. evaluates both with the **Fréchet Inception Distance (FID)** [8] and with their training curves;
3. implements three extensions: **latent-space interpolation** (morphing one face into another),
   **attribute arithmetic** (adding a smile), and a **simple DDPM** [4] to contrast its training
   stability with that of the GANs.

The main finding is that WGAN-GP's advantage is not a better image at equal training time but a
**stable, informative training signal**: its loss kept decreasing for 50 epochs, which justified
longer training and reduced FID from 53.4 to 29.9, while the DCGAN loss carried no information
about image quality. The DDPM, trained without an adversary, was the most stable of the three and
reached the best FID, at the cost of generation about four orders of magnitude slower than a GAN.

## 2. Deep Learning Methodology

### 2.1 Generative Adversarial Networks and DCGAN

A GAN [1] trains two networks against each other. The **generator** G maps a random *latent
vector* z ∈ ℝ¹⁰⁰, z ~ 𝒩(0, I), to an image. The **discriminator** D receives an image and
outputs the probability that it is real. D is trained to tell real from generated images; G is
trained to make D classify its images as real. With binary cross-entropy (BCE):

- D minimises −[log D(x) + log(1 − D(G(z)))] (real → 1, fake → 0);
- G minimises −log D(G(z)) (the "non-saturating" form recommended in [1]).

G never sees a real image: it learns only through the gradient of D's judgement, back-propagated
through D into G.

**DCGAN** [2] fixes a convolutional architecture that makes this work for images (Table 1):
the generator upsamples with transposed convolutions, the discriminator downsamples with strided
convolutions, both use Batch Normalisation [9] (except the discriminator's first layer), the
generator uses ReLU and a tanh output, the discriminator LeakyReLU(0.2). There are no pooling or
fully connected hidden layers.

*Table 1 – DCGAN architecture (kernel 4×4; stride 2 and padding 1 unless noted).*

| Generator layer | Output | Discriminator layer | Output |
|---|---|---|---|
| z | 100×1×1 | image | 3×64×64 |
| ConvT (stride 1, pad 0), BN, ReLU | 512×4×4 | Conv, LeakyReLU | 64×32×32 |
| ConvT, BN, ReLU | 256×8×8 | Conv, BN, LeakyReLU | 128×16×16 |
| ConvT, BN, ReLU | 128×16×16 | Conv, BN, LeakyReLU | 256×8×8 |
| ConvT, BN, ReLU | 64×32×32 | Conv, BN, LeakyReLU | 512×4×4 |
| ConvT, tanh | 3×64×64 | Conv (stride 1, pad 0) | 1 (logit) |
| **3,576,704 weights** | | **2,765,633 weights** | |

### 2.2 WGAN-GP

With the BCE objective, a discriminator that becomes too good outputs ≈ 0 for every fake, and
its gradients stop telling the generator how to improve. The Wasserstein GAN [10] replaces the
probability with an unbounded **critic score** C(x) and trains the critic to estimate the
Wasserstein-1 ("earth mover's") distance between the real and generated distributions:

- critic loss: 𝔼[C(G(z))] − 𝔼[C(x)];
- generator loss: −𝔼[C(G(z))].

This estimate is only valid if the critic is 1-Lipschitz (its score cannot change faster than
the image does). WGAN-GP [3] enforces this softly with a **gradient penalty**: for random
interpolations x̂ = ε·x + (1 − ε)·G(z), ε ~ U[0, 1], it adds

  λ · 𝔼[(‖∇ₓ̂ C(x̂)‖₂ − 1)²], with λ = 10.

Because a well-trained critic is now *useful* rather than harmful, it is updated
**n_critic = 5 times per generator update**. Two architectural consequences follow [3]: the
critic has no sigmoid, and **no Batch Normalisation**, since the penalty is defined per image
while BatchNorm mixes the images of a batch. The critic's real-minus-fake score gap is an estimate
of the distance between the distributions, so — unlike the DCGAN loss — it should decrease as
the generated images improve.

### 2.3 Denoising Diffusion Probabilistic Models

DDPM [4] does not use an adversary. A fixed **forward process** gradually destroys an image
with Gaussian noise over T = 1000 steps, with variances β_t rising linearly from 10⁻⁴ to 0.02.
Its closed form lets any step be reached directly:

  x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε, with ε ~ 𝒩(0, I) and ᾱ_t = ∏ₛ≤ₜ (1 − β_s).

A neural network ε_θ(x_t, t) is trained to **predict the added noise**, with the simple
mean-squared-error objective of [4]: ‖ε − ε_θ(x_t, t)‖², at a random t for each training image.
To **generate**, one starts from pure noise x_T and applies the learned reverse step 1000 times:

  x_{t−1} = (x_t − β_t/√(1 − ᾱ_t) · ε_θ(x_t, t)) / √(1 − β_t) + √β_t · z, z ~ 𝒩(0, I) (z = 0 at the last step).

The network is a **U-Net** [11]: an encoder that downsamples (64→32→16→8), a decoder that
upsamples back, and skip connections that carry each resolution's features across. Each block
is a residual block [12] with Group Normalisation [13] and SiLU activations, and the step t is
given to every block through a sinusoidal embedding [14] followed by a small MLP. Training
therefore involves **one network and one regression loss**, which is why DDPM is expected to
train stably; the price is generation speed, since every image needs 1000 network evaluations
instead of one.

### 2.4 Evaluation: Fréchet Inception Distance

FID [8] passes real and generated images through an Inception-v3 network [15] pretrained on
ImageNet and takes the 2048-dimensional activations of its last pooling layer. It fits a Gaussian
(mean μ, covariance Σ) to each set and computes the Fréchet distance

  FID = ‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2(Σ_r Σ_g)^{1/2}).

Lower is better. FID penalises both poor image quality (shifted mean) and lack of variety
(mismatched covariance, e.g. mode collapse). It depends on the number of images and on
preprocessing, so values are only compared between models evaluated with identical settings.

### 2.5 Latent-space interpolation

If the generator has learned a smooth mapping, walking between two latent vectors z_A and z_B
should produce a smooth morph between the two faces, and every intermediate image should be a
plausible face. Two paths are compared:

- **linear interpolation (lerp):** z(t) = (1 − t)·z_A + t·z_B;
- **spherical interpolation (slerp)** [16]: z(t) = [sin((1 − t)Ω)·z_A + sin(tΩ)·z_B] / sin Ω,
  where Ω is the angle between z_A and z_B.

A 100-dimensional standard-normal vector almost always has a length close to √100 = 10, so the
generator was trained on vectors lying near a sphere. The straight line between two such vectors
passes through shorter vectors, which the generator has rarely seen; slerp stays on the sphere [16].

### 2.6 Attribute arithmetic

Radford et al. [2] showed that directions in the latent space can correspond to semantic
attributes. An **attribute vector** is obtained as the difference between the mean latent vectors
of generated faces with and without the attribute:

  d_smile = mean(z | smiling) − mean(z | not smiling).

Averaging over thousands of faces cancels the other attributes, leaving the smile difference.
Adding α·d_smile to any z should make that face smile (α > 0) or stop smiling (α < 0).
Generated faces have no labels, so a **smile classifier** is trained on the real CelebA `Smiling`
annotations and used to sort generated faces. Its architecture is the DCGAN discriminator
(Table 1), trained with BCE to predict "smiling" instead of "real".

## 3. Software Design and Implementation

### 3.1 Starting point and the author's contributions

The specified starting point is the TensorFlow DCGAN tutorial [7], which trains a small DCGAN on
28×28 greyscale MNIST digits. The project was **re-implemented in PyTorch** [17], because
TensorFlow no longer supports GPUs on native Windows (the development machine) and most
reference WGAN-GP and DDPM code is written in PyTorch. Relative to the tutorial, the author:

- scaled the model to the full DCGAN architecture of [2] for 64×64 RGB faces;
- built a CelebA data pipeline with a pre-decoded cache (§3.3);
- implemented WGAN-GP in the same training script, so the two GANs differ only in their loss
  functions, the critic's normalisation, the update ratio and the optimiser settings;
- added training resumption, FID evaluation, latent interpolation, attribute arithmetic with a
  smile classifier, and a DDPM with time-budgeted training on Kaggle;
- logged every configuration and loss value for reproducibility.

### 3.2 Architecture of the software

*Table 2 – Modules (all in `src/`, each runnable with `python -m src.<module>`).*

| Module | Purpose |
|---|---|
| `data.py` | `CelebA` Dataset (images, optional attribute labels, official splits), preprocessing, `get_dataloader` |
| `build_cache.py` | one-off conversion of all images to a 64×64 uint8 array (`.npy`) |
| `models.py` | DCGAN `Generator` and `Discriminator` (`use_batchnorm` switch for the WGAN-GP critic), weight initialisation |
| `train_gan.py` | training loop for `--loss dcgan` or `--loss wgan-gp`, gradient penalty, `--resume-from` |
| `evaluate.py` | FID of each trained generator and of a real-vs-real reference |
| `interpolate.py` | lerp / slerp interpolation grids |
| `train_classifier.py` | smile classifier on real CelebA labels |
| `smile_arithmetic.py` | smile direction, edited faces, before/after measurement |
| `ddpm.py` | U-Net, noise schedule, sampling loop |
| `train_ddpm.py`, `sample_ddpm.py` | time-budgeted DDPM training; timed generation for FID |
| `figures.py` | report figures from the saved logs |

Every training run writes to `outputs/<run-name>/`: `config.json` (all hyperparameters, seed,
device and library versions), `losses.csv` (one row per step), sample grids generated from a
**fixed set of 64 latent vectors** (so the same faces can be followed through training), and the
weights. The two notebooks are thin layers over these modules: `notebooks/01_data.ipynb`
explores the data, and `notebooks/kaggle_ddpm.ipynb` clones the repository on Kaggle, prepares
the data and runs DDPM training in a "test" (≈ 20 min, speed measurement) or "full" mode.

**External libraries:** PyTorch 2.16 and torchvision 0.29 (models, training, image I/O),
NumPy (cache), pandas (attribute tables, logs), matplotlib (figures), torchmetrics 1.9 with
torch-fidelity 0.4 (FID and its Inception weights), Pillow.

### 3.3 Data pipeline and the cache

Decoding 202,599 JPEG files and resizing them every epoch ran at only 168–224 images/s on the
development machine, about 15 minutes per epoch spent reading files, while the GPU could train
on about 840 images/s. `build_cache.py` therefore applies the preprocessing once and stores all
images as raw bytes in a single 2.49 GB file, which `CelebA(cached=True)` memory-maps. The cached
images are identical to the JPEG pipeline's (maximum absolute difference 0 on 202 random images)
and load at **17,309 images/s**, about 77× faster, so training never waits for data.

### 3.4 Hardware

GANs and the classifier were trained on an NVIDIA GeForce RTX 2050 laptop GPU (4 GB) under
Windows 11 (Python 3.14, PyTorch 2.16 + CUDA 13.5). DDPM was trained on a Kaggle Tesla T4
(16 GB; Python 3.13, PyTorch 2.11).

## 4. Dataset

**CelebFaces Attributes (CelebA)** [5] contains 202,599 photographs of 10,177 celebrities, aligned
so that the eyes are at a fixed height and cropped to 178×218 pixels. Each image has 40 binary
attribute annotations (e.g. *Smiling*, *Male*, *Eyeglasses*) and an official partition into
train (162,770), validation (19,867) and test (19,962) images. The copy used is the Kaggle
mirror [6] (1.43 GB).

**Preprocessing** (Figure 1): a 140×140 centre crop keeps the face and removes most of the
background and shoulders, so the generator spends its capacity on faces; the crop is resized to
64×64, the standard DCGAN resolution, which also fits the 4 GB GPU; pixel values are scaled to
[−1, 1] to match the generator's tanh output. The generative models are trained on all 202,599
images, because unconditional generation has no held-out prediction task; the official split is
used for the smile classifier, which is trained on the train split and evaluated on the test split.

![Figure 1](figures/preprocessing.png)
*Figure 1 – Original CelebA images with the 140×140 crop (top) and the 64×64 model input (bottom).*

**Bias.** The attribute statistics show that CelebA is not representative of the general
population: 77.4% of faces are labelled *Young*, 41.7% *Male*, only 4.3% *Pale_Skin*, 6.5% wear
eyeglasses and 4.8% a hat. Generated faces inherit these proportions, so rare attributes appear
rarely. *Smiling* is nearly balanced (48.2%), which suits the smile-arithmetic extension.

## 5. Experiments and Results

### 5.1 Experimental setup

*Table 3 – Hyperparameters (all runs: seed 0, 64×64 images, latent dimension 100).*

| | DCGAN | WGAN-GP | Smile classifier | DDPM |
|---|---|---|---|---|
| Optimiser | Adam, lr 2×10⁻⁴, β (0.5, 0.999) | Adam, lr 10⁻⁴, β (0, 0.9) | Adam, lr 2×10⁻⁴, β (0.5, 0.999) | Adam, lr 2×10⁻⁴, β (0.9, 0.999) |
| Batch size | 128 | 128 | 128 | 64 |
| Other | weights 𝒩(0, 0.02) | λ = 10, n_critic = 5, same init | DCGAN discriminator | T = 1000, β 10⁻⁴→0.02 |
| Training | 5 epochs (7,910 steps) | 50 epochs (79,100 critic / 15,820 generator steps) | 2 epochs, train split | 9 h time budget (101,310 steps) |
| Hardware, time | RTX 2050, 19.6 min | RTX 2050, 77.7 + 119.9 min | RTX 2050, 3.2 min | Kaggle T4, 9 h + 63 min sampling |
| Source | [2] | [3] | — | [4] |

FID uses 10,000 generated faces per model against 10,000 random real training faces. As a
reference for the best achievable value with these settings, 10,000 real *test* faces are
evaluated the same way. Every FID was computed with two seeds (0 and 1), which change the real
reference sample, the test sample and the generator noise.

### 5.2 Training dynamics

Figure 2 contrasts the training signals of the two GANs. The DCGAN generator loss spiked up to
29.5 in the first epoch, when the discriminator briefly classified every fake with near-certainty,
and then oscillated (per-step values between about 1 and 8) around a plateau of ≈ 2.8–2.9 from
epoch 3 onwards, **while the images kept improving**: the loss carries no information about image
quality. At step 1,500 many DCGAN samples shared the same dark, glasses-like eye region, a sign of
partial mode collapse that disappeared later.

The WGAN-GP critic gap (mean critic score on real minus on generated images) instead decreased
**in every epoch**: 39.0 in epoch 1, 6.0 at epoch 5, 3.4 at epoch 20 and 2.2 at epoch 50, with no
spikes after the first epoch, and the gradient penalty stayed small (≈ 0.01–0.06), showing that
the Lipschitz constraint was respected. Because this curve was still falling at epoch 20, training
was continued to 50 epochs (§5.4).

![Figure 2](figures/losses.png)
*Figure 2 – Left: DCGAN losses (light: raw per-step values, dark: moving average). Middle: WGAN-GP
critic gap on a log scale; the dashed line marks where training was resumed. Right: DDPM
noise-prediction loss on a log scale over 9 hours of training.*

### 5.3 Sample quality and FID

*Table 4 – FID (lower is better), 10,000 images per set.*

| Model | Training | FID, seed 0 | FID, seed 1 | Mean |
|---|---|---|---|---|
| Real test faces (reference) | — | 2.64 | 2.71 | 2.7 |
| DCGAN | 5 epochs, 19.6 min | 53.44 | 52.23 | 52.8 |
| WGAN-GP | 20 epochs, 77.7 min | 53.91 | 52.93 | 53.4 |
| WGAN-GP | 50 epochs, 197.6 min | **30.23** | **29.53** | **29.9** |

Changing only the seed moves FID by about 1.0–1.2 for the same model, while DCGAN after 5 epochs
and WGAN-GP after 20 epochs differ by only 0.5–0.7: **at this point the two GANs are tied**, and
WGAN-GP needed four times the training time to reach the same quality, because its generator is
updated only once per five batches. At equal wall-clock time (≈ 20 minutes), WGAN-GP's samples are
clearly blurrier than DCGAN's. After 50 epochs, WGAN-GP reaches an FID of 29.9, a 44% improvement
far beyond the seed variation, with sharper eyes, teeth and hair and fewer distorted faces
(Figure 3). A small FID experiment also confirmed the known small-sample bias of FID: with only
500 images, the same models scored 82 and 80.

![Figure 3](figures/samples_comparison.png)
*Figure 3 – Samples at the end of each run: DCGAN, WGAN-GP after 20 and 50 epochs (the same 64
fixed latent vectors), and 64 of the 2,000 DDPM faces used for FID.*

### 5.4 Continued training

The 20-epoch run was resumed for 30 more epochs from its saved weights. The first sample grid of
the resumed run was pixel-identical to the final grid of the original run, confirming a correct
restart. The optimiser state had not been saved in the first run, so Adam's moment estimates
restarted from zero at epoch 21; no instability followed (Figure 2). Subsequent runs save the
optimiser state as well.

### 5.5 Latent interpolation

For 8 random pairs of latent vectors, 10 evenly spaced points were generated along each path
(Figure 4). Every intermediate image is a plausible face and the transitions are smooth: glasses
fade in, a blonde woman becomes a dark-haired man, a smile fades, the background colour shifts.
This indicates that the generator has learned a continuous representation of faces rather than
memorising individual training images. The mean latent-vector length along the path confirms the
motivation for slerp: with lerp it drops from 9.6 to **6.8** at the midpoint, while with slerp it
stays between 9.6 and 9.8. Visually the two are very similar; lerp's middle frames appear
slightly lower in contrast (a visual impression, not measured).

![Figure 4](figures/interpolation_slerp_wgan-gp-50.png)
*Figure 4 – Spherical interpolation with the 50-epoch WGAN-GP generator; each row morphs face A
(left) into face B (right).*

### 5.6 Smile arithmetic

The smile classifier reached **90.6% accuracy** on the 19,500 test faces it never saw during
training (the majority-class baseline is ≈ 52%). Applied to 10,000 faces from the 50-epoch
generator, it labelled 4,032 as confidently smiling (p > 0.9) and 3,367 as confidently not smiling
(p < 0.1); the difference of their mean latent vectors gives a smile direction of length 1.99
(compared with ≈ 10 for a latent vector itself). Table 5 shows the effect of adding α times this
direction to 1,000 new latent vectors, measured by the same classifier.

*Table 5 – Share of faces classified as smiling after adding α·d_smile.*

| α | −1 | −0.5 | 0 (original) | +0.5 | +1 | +1.5 | +2 |
|---|---|---|---|---|---|---|---|
| Smiling | 3.5% | 18.3% | 51.5% | 86.3% | 97.9% | 99.9% | 100% |

Visually (Figure 5), identity is largely preserved while the mouth opens into a smile and the
cheeks rise. Two limitations must be stated. First, the direction is **entangled** with other
attributes: at large α some faces also become lighter or warmer in colour, and one male face
looks more feminine, because in CelebA smiling correlates with other attributes that the
averaging does not remove. Second, the evaluation is **circular**: the same classifier defines the
direction and measures its effect, and it was trained on real faces but applied to generated ones,
so the near-100% figures are optimistic.

![Figure 5](figures/smile_wgan-gp-50.png)
*Figure 5 – Smile arithmetic: each row is one face, with α = −1, −0.5, 0, +0.5, +1, +1.5, +2 from
left to right (the original face is the middle column).*

### 5.7 DDPM compared with the GANs

The DDPM was trained on a Kaggle Tesla T4 for a fixed budget of 9 hours (101,310 steps, about 32
passes over CelebA), after which 2,000 faces were generated for FID. The 4.2-million-weight U-Net trains at 3.50 steps/s (224 images/s) on the Kaggle
T4 and at 1.66 steps/s on the RTX 2050, against ≈ 840 images/s for either GAN on the RTX 2050.
Generation is the main cost: **≈ 1.9 s per image** on the T4, compared with a single forward pass
(thousands of images per second) for a GAN generator. Generating the 10,000 images used for the
GAN FIDs would take about 5 hours, so all models are compared on 2,000 images. Generating the 2,000
images took 62.9 minutes (1.89 s per image).

**Training stability.** The DDPM loss (Figure 2, right) fell from 1.15 at the first step to ≈ 0.02
within 30 minutes and then decreased slowly and steadily: the 30-minute average was 0.019 after
1 hour, 0.017 after 4 hours and 0.016 after 9 hours. After the first 1,000 steps no single batch
exceeded 0.052. There is no adversary, so there are no spikes, no oscillation and no mode collapse:
the samples cover ages, skin tones, hair styles, glasses and poses as widely as the GANs' (Figure 3).
As with DCGAN, however, the loss is a poor guide to image quality: it barely changed after the
first hour while the samples kept improving. In the early grids many samples were uniformly
tinted or single-coloured, with correct face shapes but drifting colours; this disappeared with
longer training and is commonly reduced in larger implementations by averaging the weights (EMA),
which this simplified model omits.

*Table 6 – FID on 2,000 images per set (all models, two seeds). FID is biased upwards for small
samples, so these values are higher than in Table 4 and only comparable with each other.*

| Model | FID, seed 0 | FID, seed 1 | Mean |
|---|---|---|---|
| Real test faces (reference) | 11.66 | 11.58 | 11.6 |
| DCGAN, 5 epochs | 61.53 | 60.81 | 61.2 |
| WGAN-GP, 20 epochs | 61.37 | 61.01 | 61.2 |
| WGAN-GP, 50 epochs | 38.85 | 37.80 | 38.3 |
| DDPM, 9 h | **31.88** | **30.55** | **31.2** |

The ranking of the GANs is the same as with 10,000 images, and **the DDPM obtains the best FID**,
about 7 points below the 50-epoch WGAN-GP, well beyond the seed variation. (The DDPM's 2,000
faces were generated once, so between seeds only the real reference sample changes for it.) Its
failures are different from the GANs': instead of distorted features, a few samples are washed
out or almost blank. The price is generation time, roughly four orders of magnitude slower than
a GAN, and a longer training run on a faster GPU (9 h on a T4 against 3.3 h on the RTX 2050 for
WGAN-GP), so the comparison is not at equal compute.

### 5.8 Reproducibility

All hyperparameters, seeds and library versions are stored with each run, and every figure is
regenerated from the saved logs by `src/figures.py`. Fixed seeds determine the initial weights,
the latent vectors and the data order, but not bit-identical results: two runs of the same DCGAN
configuration on the same GPU agreed at step 1 and diverged afterwards (e.g. generator loss 7.6
vs 20.5 at step 40), because some cuDNN kernels are non-deterministic and adversarial training
amplifies small differences. Results should therefore be reproduced within the seed variation
reported above, not exactly.

## 6. Conclusion

A DCGAN baseline and the specified WGAN-GP were implemented in PyTorch from a TensorFlow MNIST
tutorial and trained on CelebA at 64×64, together with three extensions. The main observations:

- **Stability, not speed, is WGAN-GP's advantage.** At equal quality (FID ≈ 53) WGAN-GP needed
  four times DCGAN's training time, but its critic gap decreased smoothly in every epoch, while
  the DCGAN loss spiked early and then plateaued regardless of image quality. Because the WGAN-GP
  curve showed that the model was still improving, training was extended, and FID fell to 29.9.
- **The latent space is smooth and partly interpretable.** Interpolations produce plausible faces
  at every step, and a single averaged direction turns 98% of faces into smiling ones at α = 1,
  but that direction also carries correlated attributes.
- **The DDPM gave the best samples and the most stable training.** With one network and a
  regression loss, its loss curve had no spikes and it reached the lowest FID (31.2 against 38.3
  for WGAN-GP on 2,000 images), but generating one face takes 1,000 network passes (1.9 s on a T4)
  instead of one.

**Difficulties.** Reading JPEG images was a bottleneck, solved with a pre-decoded cache; the 4 GB
laptop GPU limited the resolution and the DDPM experiment, which was moved to Kaggle; GPU
non-determinism made exact replication impossible, so variation is reported across seeds.

**Limitations.** DCGAN was not trained for longer than 5 epochs, so the comparison is not a race
at equal training budgets; FID values depend on resolution and sample size and are not comparable
with published numbers; the smile evaluation relies on the same classifier that defines the
direction; and the DDPM is simplified (one residual block per resolution, no attention, no weight
averaging) and trained for hours rather than the days used in [4].

**Future work.** Train DCGAN for the same number of epochs as WGAN-GP; disentangle attribute
directions (for example by subtracting the components of correlated attributes such as gender);
replace DDPM's 1000-step sampling with a faster sampler such as DDIM [18]; add self-attention and
weight averaging to the U-Net [4, 19]; and move to higher resolutions with progressively grown or
style-based generators [20].

## 7. References

[1] I. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, Y. Bengio. Generative adversarial nets. *Advances in Neural Information Processing Systems 27 (NeurIPS)*, 2014.

[2] A. Radford, L. Metz, S. Chintala. Unsupervised representation learning with deep convolutional generative adversarial networks. *International Conference on Learning Representations (ICLR)*, 2016.

[3] I. Gulrajani, F. Ahmed, M. Arjovsky, V. Dumoulin, A. C. Courville. Improved training of Wasserstein GANs. *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017.

[4] J. Ho, A. Jain, P. Abbeel. Denoising diffusion probabilistic models. *Advances in Neural Information Processing Systems 33 (NeurIPS)*, 2020.

[5] Z. Liu, P. Luo, X. Wang, X. Tang. Deep learning face attributes in the wild. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2015.

[6] J. Li. CelebFaces Attributes (CelebA) Dataset. https://www.kaggle.com/datasets/jessicali9530/celeba-dataset, 2018.

[7] TensorFlow. Deep Convolutional Generative Adversarial Network. https://www.tensorflow.org/tutorials/generative/dcgan.

[8] M. Heusel, H. Ramsauer, T. Unterthiner, B. Nessler, S. Hochreiter. GANs trained by a two time-scale update rule converge to a local Nash equilibrium. *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017.

[9] S. Ioffe, C. Szegedy. Batch normalization: Accelerating deep network training by reducing internal covariate shift. *International Conference on Machine Learning (ICML)*, 2015.

[10] M. Arjovsky, S. Chintala, L. Bottou. Wasserstein generative adversarial networks. *International Conference on Machine Learning (ICML)*, 2017.

[11] O. Ronneberger, P. Fischer, T. Brox. U-Net: Convolutional networks for biomedical image segmentation. *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015.

[12] K. He, X. Zhang, S. Ren, J. Sun. Deep residual learning for image recognition. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.

[13] Y. Wu, K. He. Group normalization. *European Conference on Computer Vision (ECCV)*, 2018.

[14] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, Ł. Kaiser, I. Polosukhin. Attention is all you need. *Advances in Neural Information Processing Systems 30 (NeurIPS)*, 2017.

[15] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, Z. Wojna. Rethinking the Inception architecture for computer vision. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2016.

[16] T. White. Sampling generative networks. arXiv:1609.04468, 2016.

[17] A. Paszke et al. PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32 (NeurIPS)*, 2019.

[18] J. Song, C. Meng, S. Ermon. Denoising diffusion implicit models. *International Conference on Learning Representations (ICLR)*, 2021.

[19] A. Q. Nichol, P. Dhariwal. Improved denoising diffusion probabilistic models. *International Conference on Machine Learning (ICML)*, 2021.

[20] T. Karras, S. Laine, T. Aila. A style-based generator architecture for generative adversarial networks. *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.
