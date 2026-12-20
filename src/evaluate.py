"""Evaluation: FID scores and loss-curve plots for the trained GANs.

FID (Frechet Inception Distance): a pretrained Inception network turns each image into
2048 numbers; we compare the mean and spread of those numbers for real vs generated faces.
Lower = generated faces are closer to real ones (both quality and variety).

Run:  python -m src.evaluate
Writes outputs/figures/fid.csv and outputs/figures/losses.png
"""
import argparse
import csv

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics.image.fid import FrechetInceptionDistance

from src.data import ROOT, CelebA, denormalize
from src.models import Z_DIM, Generator

OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"
STEPS_PER_EPOCH = 1582


def real_images(split, n, batch_size, seed):
    """n random real faces from one CelebA split, as [0, 1] floats."""
    ds = CelebA(split=split, cached=True)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    for x in DataLoader(Subset(ds, idx.tolist()), batch_size=batch_size):
        yield denormalize(x)


def fake_images(run, n, batch_size, device, seed):
    """n faces from a trained generator, as [0, 1] floats."""
    G = Generator().to(device)
    G.load_state_dict(torch.load(OUT / run / "generator.pt", map_location=device))
    G.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            z = torch.randn(min(batch_size, n - i), Z_DIM, device=device, generator=gen)
            yield denormalize(G(z))


def compute_fids(runs, n, batch_size, device, seed):
    # normalize=True: images are floats in [0, 1]. reset_real_features=False: the real
    # statistics are computed once and reused for every model.
    fid = FrechetInceptionDistance(feature=2048, normalize=True,
                                   reset_real_features=False).to(device)
    for x in real_images("train", n, batch_size, seed):
        fid.update(x.to(device), real=True)

    # Reference: a second set of *real* faces (test split) in place of generated ones.
    # This is the best score achievable with these settings.
    sources = {"real (test split)": real_images("test", n, batch_size, seed)}
    sources.update({run: fake_images(run, n, batch_size, device, seed) for run in runs})

    results = []
    for name, images in sources.items():
        fid.reset()
        for x in images:
            fid.update(x.to(device), real=False)
        score = fid.compute().item()
        print(f"FID {name:20s} {score:7.2f}")
        results.append((name, round(score, 2)))
    return results


def plot_losses():
    d = pd.read_csv(OUT / "dcgan" / "losses.csv")
    w = pd.read_csv(OUT / "wgan-gp" / "losses.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(d.step / STEPS_PER_EPOCH, d.loss_G, color="tab:orange", alpha=0.25, lw=0.5)
    ax1.plot(d.step / STEPS_PER_EPOCH, d.loss_G.rolling(200).mean(),
             color="tab:orange", label="generator loss")
    ax1.plot(d.step / STEPS_PER_EPOCH, d.loss_D.rolling(200).mean(),
             color="tab:blue", label="discriminator loss")
    ax1.set(title="DCGAN", xlabel="epoch", ylabel="BCE loss (light = raw, dark = moving avg.)")
    ax1.legend()

    gap = w.D_real - w.D_fake
    ax2.plot(w.step / STEPS_PER_EPOCH, gap.rolling(500).mean(), color="tab:green")
    ax2.set(title="WGAN-GP", xlabel="epoch", yscale="log",
            ylabel="critic score(real) − score(fake), log scale")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "losses.png", dpi=150)
    print("saved", FIG_DIR / "losses.png")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["dcgan", "wgan-gp"])
    p.add_argument("--n", type=int, default=10_000, help="images per set")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_losses()

    results = compute_fids(args.runs, args.n, args.batch_size, device, args.seed)
    with open(FIG_DIR / "fid.csv", "w", newline="") as f:
        csv.writer(f).writerows([("model", "fid")] + results)


if __name__ == "__main__":
    main()
