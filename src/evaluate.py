"""Evaluation: FID scores for the trained GANs (report figures: src/figures.py).

FID (Frechet Inception Distance): a pretrained Inception network turns each image into
2048 numbers; we compare the mean and spread of those numbers for real vs generated faces.
Lower = generated faces are closer to real ones (both quality and variety).

Run:  python -m src.evaluate
      python -m src.evaluate --n 2000 --runs dcgan wgan-gp wgan-gp-50 ddpm-64 --out fid_2000.csv
Writes outputs/figures/fid.csv (or --out). A run without generator.pt (the DDPM) is scored
from its saved faces, outputs/<run>/generated_<n>.npy, so those faces are the same for every seed.
"""
import argparse
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchmetrics.image.fid import FrechetInceptionDistance

from src.data import ROOT, CelebA, denormalize
from src.models import Z_DIM, Generator

OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"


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


def saved_images(run, n, batch_size):
    """n faces saved by src.sample_ddpm (DDPM sampling is too slow to redo here)."""
    faces = np.load(OUT / run / f"generated_{n}.npy")       # uint8, N x 3 x H x W
    for i in range(0, n, batch_size):
        yield torch.from_numpy(faces[i:i + batch_size]).float() / 255


def fake_source(run, n, batch_size, device, seed):
    if (OUT / run / "generator.pt").exists():
        return fake_images(run, n, batch_size, device, seed)
    return saved_images(run, n, batch_size)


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
    sources.update({run: fake_source(run, n, batch_size, device, seed) for run in runs})

    results = []
    for name, images in sources.items():
        fid.reset()
        for x in images:
            fid.update(x.to(device), real=False)
        score = fid.compute().item()
        print(f"FID {name:20s} {score:7.2f}")
        results.append((name, round(score, 2)))
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["dcgan", "wgan-gp"])
    p.add_argument("--n", type=int, default=10_000, help="images per set")
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="fid.csv", help="file name in outputs/figures/")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    results = compute_fids(args.runs, args.n, args.batch_size, device, args.seed)
    with open(FIG_DIR / args.out, "w", newline="") as f:
        csv.writer(f).writerows([("model", "fid")] + results)


if __name__ == "__main__":
    main()
