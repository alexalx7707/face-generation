"""Train a GAN on CelebA 64x64.

Run from the repo root, e.g.:
    python -m src.train_gan --epochs 5 --run-name dcgan
    python -m src.train_gan --epochs 1 --limit 5000 --run-name test   (quick test)

Everything a run produces goes to outputs/<run-name>/:
    config.json        all settings + library versions (for the report)
    losses.csv         loss values at every step
    samples/           image grids from the same fixed noise, every --sample-every steps
    generator.pt, discriminator.pt   trained weights, saved after every epoch
"""

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torchvision.utils import save_image

from src.data import ROOT, denormalize, get_dataloader
from src.models import Z_DIM, Discriminator, Generator, init_weights


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="dcgan")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)      # DCGAN paper
    p.add_argument("--beta1", type=float, default=0.5)    # DCGAN paper
    p.add_argument("--limit", type=int, default=None, help="use only the first N images (quick tests)")
    p.add_argument("--sample-every", type=int, default=500, help="save an image grid every N steps")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)  # same seed -> same starting weights, noise and data order
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = ROOT / "outputs" / args.run_name
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    config = vars(args) | {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    loader = get_dataloader(batch_size=args.batch_size, cached=True, limit=args.limit)

    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    # One optimizer per network: each one only ever updates its own network's weights.
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, 0.999))

    # Sigmoid + binary cross-entropy in one, numerically safer than doing them separately.
    bce = nn.BCEWithLogitsLoss()

    # The same 64 noise vectors every time, so the sample grids show the same faces forming.
    fixed_noise = torch.randn(64, Z_DIM, device=device)

    def save_samples(step):
        G.eval()               # BatchNorm: use its learned statistics, not this batch's
        with torch.no_grad():  # no training here, so skip gradient bookkeeping
            images = G(fixed_noise)
        G.train()
        save_image(denormalize(images), out_dir / "samples" / f"step_{step:06d}.png", nrow=8)

    log_file = open(out_dir / "losses.csv", "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["step", "epoch", "loss_D", "loss_G", "D_real", "D_fake"])

    print(f"{len(loader.dataset):,} images, {len(loader):,} steps per epoch, device {config['device']}")
    save_samples(0)  # what the untrained generator makes: noise
    step, start = 0, time.time()

    for epoch in range(1, args.epochs + 1):
        for real in loader:
            real = real.to(device)
            b = real.size(0)
            ones = torch.ones(b, device=device)    # label "real"
            zeros = torch.zeros(b, device=device)  # label "fake"

            fake = G(torch.randn(b, Z_DIM, device=device))

            # ---- 1. Train D: real -> 1, fake -> 0 ----
            # .detach(): D's loss must not reach back into G; G is not trained in this half.
            d_real = D(real)
            d_fake = D(fake.detach())
            loss_D = bce(d_real, ones) + bce(d_fake, zeros)
            opt_D.zero_grad()   # clear the previous step's gradients
            loss_D.backward()   # compute the gradients (directions to move each weight)
            opt_D.step()        # move D's weights a little

            # ---- 2. Train G: wants D to say 1 for its fakes ----
            # The gradient flows back through D into G; only opt_G moves weights here.
            loss_G = bce(D(fake), ones)
            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

            step += 1
            # D_real / D_fake: D's average "probability real" for real and fake images.
            log.writerow([step, epoch, f"{loss_D.item():.4f}", f"{loss_G.item():.4f}",
                          f"{torch.sigmoid(d_real).mean().item():.3f}",
                          f"{torch.sigmoid(d_fake).mean().item():.3f}"])

            if step % args.sample_every == 0:
                save_samples(step)
            if step % 100 == 0:
                speed = step * args.batch_size / (time.time() - start)
                print(f"epoch {epoch} step {step:,}  loss_D {loss_D.item():.3f}  "
                      f"loss_G {loss_G.item():.3f}  ({speed:,.0f} img/s)", flush=True)

        torch.save(G.state_dict(), out_dir / "generator.pt")
        torch.save(D.state_dict(), out_dir / "discriminator.pt")
        print(f"epoch {epoch} done, {(time.time() - start) / 60:.1f} min so far", flush=True)

    save_samples(step)
    log_file.close()
    print(f"finished: {step:,} steps in {(time.time() - start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
