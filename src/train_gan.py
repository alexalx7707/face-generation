"""Train a GAN on CelebA 64x64: DCGAN or WGAN-GP.

Run from the repo root, e.g.:
    python -m src.train_gan --loss dcgan   --epochs 5  --run-name dcgan
    python -m src.train_gan --loss wgan-gp --epochs 10 --run-name wgan-gp
    python -m src.train_gan --epochs 1 --limit 5000 --run-name test   (quick test)

The two GANs share everything (data, generator, loop) except:
    - the discriminator's loss (BCE vs Wasserstein + gradient penalty) and the generator's loss
    - BatchNorm in the discriminator (DCGAN only)
    - how often the generator is trained (every step vs every 5th step)
    - Adam settings (each from its own paper)

Everything a run produces goes to outputs/<run-name>/:
    config.json        all settings + library versions (for the report)
    losses.csv         loss values at every step
    samples/           image grids from the same fixed noise, every --sample-every steps
    generator.pt, discriminator.pt   trained weights, saved after every epoch
    opt_G.pt, opt_D.pt               optimizer state, so --resume-from can continue seamlessly

Continue an earlier run for more epochs (writes to a new folder, the old run stays intact):
    python -m src.train_gan --loss wgan-gp --resume-from wgan-gp --epochs 30 --run-name wgan-gp-50
"""

import argparse
import csv
import json
import platform
import time

import torch
import torch.nn as nn
import torchvision
from torchvision.utils import save_image

from src.data import ROOT, denormalize, get_dataloader
from src.models import Z_DIM, Discriminator, Generator, init_weights

# Paper defaults: DCGAN (Radford et al., 2015) and WGAN-GP (Gulrajani et al., 2017).
DEFAULTS = {
    "dcgan":   {"lr": 2e-4, "beta1": 0.5, "beta2": 0.999, "n_critic": 1},
    "wgan-gp": {"lr": 1e-4, "beta1": 0.0, "beta2": 0.9,   "n_critic": 5},
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--loss", choices=["dcgan", "wgan-gp"], default="dcgan")
    p.add_argument("--run-name", default=None, help="output folder name (default: the loss name)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    # Left empty -> filled in from DEFAULTS for the chosen loss.
    p.add_argument("--lr", type=float)
    p.add_argument("--beta1", type=float)
    p.add_argument("--beta2", type=float)
    p.add_argument("--n-critic", type=int, help="discriminator steps per generator step")
    p.add_argument("--gp-weight", type=float, default=10.0, help="WGAN-GP penalty weight (lambda)")
    p.add_argument("--limit", type=int, default=None, help="use only the first N images (quick tests)")
    p.add_argument("--sample-every", type=int, default=500, help="save an image grid every N steps")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume-from", default=None,
                   help="continue training from the weights of this earlier run (outputs/<name>)")
    args = p.parse_args()

    for key, value in DEFAULTS[args.loss].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.run_name = args.run_name or args.loss
    return args


def gradient_penalty(D, real, fake):
    """WGAN-GP: the critic's score must not change faster than 1 per unit change of the image.

    1. Mix each real image with a fake one at a random ratio.
    2. Ask how steeply the critic's score changes at that mixed image (the gradient).
    3. Penalise any steepness different from 1.
    """
    eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)  # one mixing ratio per image
    mixed = (eps * real + (1 - eps) * fake).requires_grad_(True)
    scores = D(mixed)
    # Gradient of the scores w.r.t. the mixed images' pixels.
    # create_graph=True: the penalty itself must be trainable, so keep track of how it was computed.
    grads = torch.autograd.grad(scores.sum(), mixed, create_graph=True)[0]
    steepness = grads.view(grads.size(0), -1).norm(2, dim=1)  # one number per image
    return ((steepness - 1) ** 2).mean()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)  # same seed -> same starting weights, noise and data order
    device = "cuda" if torch.cuda.is_available() else "cpu"
    wgan = args.loss == "wgan-gp"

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
    # WGAN-GP: no BatchNorm in the critic - the penalty is per image, BatchNorm mixes the batch.
    D = Discriminator(use_batchnorm=not wgan).to(device)
    G.apply(init_weights)
    D.apply(init_weights)

    # One optimizer per network: each one only ever updates its own network's weights.
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))

    # DCGAN: sigmoid + binary cross-entropy in one, numerically safer than doing them separately.
    bce = nn.BCEWithLogitsLoss()

    # The same 64 noise vectors every time, so the sample grids show the same faces forming.
    # (Created after the same random calls as in the original run, so a resumed run gets the same ones.)
    fixed_noise = torch.randn(64, Z_DIM, device=device)

    # Resume: load the earlier run's weights (and optimizer state, if it was saved) and continue
    # counting steps and epochs from where it stopped.
    start_step, start_epoch = 0, 0
    if args.resume_from:
        src = ROOT / "outputs" / args.resume_from
        G.load_state_dict(torch.load(src / "generator.pt", map_location=device))
        D.load_state_dict(torch.load(src / "discriminator.pt", map_location=device))
        if (src / "opt_G.pt").exists():
            opt_G.load_state_dict(torch.load(src / "opt_G.pt", map_location=device))
            opt_D.load_state_dict(torch.load(src / "opt_D.pt", map_location=device))
        else:
            print("note: no optimizer state saved in that run - Adam restarts from zero")
        with open(src / "losses.csv") as f:
            last = list(csv.DictReader(f))[-1]
        start_step, start_epoch = int(last["step"]), int(last["epoch"])
        print(f"resuming from {src} at step {start_step:,}, epoch {start_epoch}")

    def save_samples(step):
        G.eval()               # BatchNorm: use its learned statistics, not this batch's
        with torch.no_grad():  # no training here, so skip gradient bookkeeping
            images = G(fixed_noise)
        G.train()
        save_image(denormalize(images), out_dir / "samples" / f"step_{step:06d}.png", nrow=8)

    log_file = open(out_dir / "losses.csv", "w", newline="")
    log = csv.writer(log_file)
    # D_real / D_fake: D's mean output on real / fake images -
    # a probability for DCGAN, a raw critic score for WGAN-GP.
    log.writerow(["step", "epoch", "loss_D", "loss_G", "D_real", "D_fake", "gp"])

    print(f"{args.loss}: {len(loader.dataset):,} images, {len(loader):,} steps per epoch, "
          f"generator trained every {args.n_critic} step(s), device {config['device']}")
    step, start, loss_G = start_step, time.time(), None
    save_samples(step)  # starting point (a fresh run: pure noise)

    for epoch in range(start_epoch + 1, start_epoch + args.epochs + 1):
        for real in loader:
            real = real.to(device)
            b = real.size(0)
            fake = G(torch.randn(b, Z_DIM, device=device))

            # ---- 1. Train D (the critic, for WGAN-GP) ----
            # .detach(): D's loss must not reach back into G; G is not trained in this half.
            d_real = D(real)
            d_fake = D(fake.detach())
            if wgan:
                # Critic wants high scores for real, low for fake -> minimise fake - real.
                gp = gradient_penalty(D, real, fake.detach())
                loss_D = d_fake.mean() - d_real.mean() + args.gp_weight * gp
            else:
                # real -> 1, fake -> 0
                loss_D = bce(d_real, torch.ones(b, device=device)) + bce(d_fake, torch.zeros(b, device=device))
            opt_D.zero_grad()   # clear the previous step's gradients
            loss_D.backward()   # compute the gradients (directions to move each weight)
            opt_D.step()        # move D's weights a little

            step += 1

            # ---- 2. Train G, every n_critic steps (DCGAN: every step) ----
            # The gradient flows back through D into G; only opt_G moves weights here.
            if step % args.n_critic == 0:
                d_out = D(fake)
                if wgan:
                    loss_G = -d_out.mean()  # wants the critic to score its fakes high
                else:
                    loss_G = bce(d_out, torch.ones(b, device=device))  # wants D to say "real"
                opt_G.zero_grad()
                loss_G.backward()
                opt_G.step()

            if not wgan:  # DCGAN: log probabilities, easier to read than raw scores
                d_real, d_fake = torch.sigmoid(d_real), torch.sigmoid(d_fake)
            log.writerow([step, epoch, f"{loss_D.item():.4f}",
                          f"{loss_G.item():.4f}" if step % args.n_critic == 0 else "",
                          f"{d_real.mean().item():.3f}",
                          f"{d_fake.mean().item():.3f}",
                          f"{gp.item():.4f}" if wgan else ""])

            if step % args.sample_every == 0:
                save_samples(step)
            if step % 100 == 0:
                speed = (step - start_step) * args.batch_size / (time.time() - start)
                print(f"epoch {epoch} step {step:,}  loss_D {loss_D.item():.3f}  "
                      f"loss_G {loss_G.item():.3f}  ({speed:,.0f} img/s)", flush=True)

        torch.save(G.state_dict(), out_dir / "generator.pt")
        torch.save(D.state_dict(), out_dir / "discriminator.pt")
        torch.save(opt_G.state_dict(), out_dir / "opt_G.pt")  # Adam's memory, for --resume-from
        torch.save(opt_D.state_dict(), out_dir / "opt_D.pt")
        print(f"epoch {epoch} done, {(time.time() - start) / 60:.1f} min so far", flush=True)

    save_samples(step)
    log_file.close()
    print(f"finished: {step - start_step:,} steps in {(time.time() - start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
