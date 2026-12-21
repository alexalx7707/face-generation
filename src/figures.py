"""Report figures from the saved training outputs (no training, no GPU needed).

Run:  python -m src.figures
Writes to outputs/figures/:
    losses.png              DCGAN losses vs WGAN-GP critic gap (all 50 epochs) [+ DDPM loss, if trained]
    samples_comparison.png  final sample grids of each model side by side
"""
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.data import ROOT

OUT = ROOT / "outputs"
FIG_DIR = OUT / "figures"
STEPS_PER_EPOCH = 1582  # batches of 128 in one pass over CelebA (GANs)


def wgan_losses():
    """The 20-epoch run plus its continuation to 50 epochs, as one table."""
    parts = [pd.read_csv(OUT / run / "losses.csv") for run in ["wgan-gp", "wgan-gp-50"]
             if (OUT / run / "losses.csv").exists()]
    return pd.concat(parts, ignore_index=True)


def plot_losses():
    ddpm_log = OUT / "ddpm-64" / "losses.csv"
    panels = 3 if ddpm_log.exists() else 2
    fig, axes = plt.subplots(1, panels, figsize=(6 * panels, 4))

    d = pd.read_csv(OUT / "dcgan" / "losses.csv")
    ax = axes[0]
    ax.plot(d.step / STEPS_PER_EPOCH, d.loss_G, color="tab:orange", alpha=0.25, lw=0.5)
    ax.plot(d.step / STEPS_PER_EPOCH, d.loss_G.rolling(200).mean(), color="tab:orange",
            label="generator loss")
    ax.plot(d.step / STEPS_PER_EPOCH, d.loss_D.rolling(200).mean(), color="tab:blue",
            label="discriminator loss")
    ax.set(title="DCGAN", xlabel="epoch", ylabel="BCE loss (light = raw, dark = moving avg.)")
    ax.legend()

    w = wgan_losses()
    ax = axes[1]
    ax.plot(w.step / STEPS_PER_EPOCH, (w.D_real - w.D_fake).rolling(500).mean(), color="tab:green")
    ax.axvline(20, color="grey", ls="--", lw=0.8)
    ax.text(20.5, ax.get_ylim()[1] * 0.5, "resumed\n(epoch 21)", color="grey", fontsize=8)
    ax.set(title="WGAN-GP", xlabel="epoch", yscale="log",
           ylabel="critic score(real) − score(fake), log scale")

    if panels == 3:
        p = pd.read_csv(ddpm_log)
        ax = axes[2]
        ax.plot(p.minutes / 60, p.loss, color="tab:purple", alpha=0.2, lw=0.5)
        ax.plot(p.minutes / 60, p.loss.rolling(1000).mean(), color="tab:purple")
        ax.set(title="DDPM", xlabel="hours of training (Kaggle T4)", yscale="log",
               ylabel="noise-prediction MSE (light = raw, dark = moving avg.)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "losses.png", dpi=150)
    plt.close(fig)
    print("saved", FIG_DIR / "losses.png")


def plot_samples():
    grids = [("DCGAN, 5 epochs", OUT / "dcgan" / "samples" / "step_007910.png"),
             ("WGAN-GP, 20 epochs", OUT / "wgan-gp" / "samples" / "step_031640.png"),
             ("WGAN-GP, 50 epochs", OUT / "wgan-gp-50" / "samples" / "step_079100.png"),
             ("DDPM", OUT / "ddpm-64" / "generated_grid.png")]
    grids = [(title, path) for title, path in grids if path.exists()]
    fig, axes = plt.subplots(1, len(grids), figsize=(5 * len(grids), 5.4))
    for ax, (title, path) in zip(axes, grids):
        ax.imshow(Image.open(path))
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "samples_comparison.png", dpi=150)
    plt.close(fig)
    print("saved", FIG_DIR / "samples_comparison.png")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_losses()
    plot_samples()
