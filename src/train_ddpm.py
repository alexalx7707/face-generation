"""Train the DDPM on CelebA (extension 3), with a time budget instead of a number of epochs.

Each training step:
    1. take a batch of real faces
    2. pick a random step t (0..999) for each face and add that much noise
    3. the U-Net guesses the noise; loss = mean squared error between guess and true noise
One network, one simple loss, no opponent.

Run, e.g.:
    python -m src.train_ddpm --image-size 64 --hours 6 --run-name ddpm-64
    python -m src.train_ddpm --image-size 64 --minutes 3 --run-name ddpm-speedtest   (quick test)

Writes outputs/<run-name>/: config.json, losses.csv, samples/, unet.pt (+ opt.pt for resuming)
"""
import argparse
import csv
import json
import platform
import time

import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from src.data import ROOT, denormalize, get_dataloader
from src.ddpm import Diffusion, UNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", default="ddpm")
    p.add_argument("--image-size", type=int, default=64, choices=[32, 64])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--hours", type=float, default=0, help="training time budget")
    p.add_argument("--minutes", type=float, default=0, help="added to --hours (handy for tests)")
    p.add_argument("--sample-every", type=float, default=30, help="minutes between sample grids")
    p.add_argument("--limit", type=int, default=None, help="use only the first N images")
    p.add_argument("--resume-from", default=None, help="continue from outputs/<name>/unet.pt")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    budget = args.hours * 3600 + args.minutes * 60
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "outputs" / args.run_name
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    config = vars(args) | {
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "python": platform.python_version(), "torch": torch.__version__}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2))

    loader = get_dataloader(args.batch_size, cached=True, limit=args.limit,
                            image_size=args.image_size)
    model = UNet().to(device)
    diffusion = Diffusion(device=device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    step = 0
    if args.resume_from:
        src = ROOT / "outputs" / args.resume_from
        model.load_state_dict(torch.load(src / "unet.pt", map_location=device))
        opt.load_state_dict(torch.load(src / "opt.pt", map_location=device))
        with open(src / "losses.csv") as f:
            step = int(list(csv.DictReader(f))[-1]["step"])
        print(f"resuming from {src} at step {step:,}")

    def save(tag):
        torch.save(model.state_dict(), out_dir / "unet.pt")
        torch.save(opt.state_dict(), out_dir / "opt.pt")
        model.eval()
        t0 = time.time()
        images = diffusion.sample(model, 64, args.image_size, device)
        model.train()
        save_image(denormalize(images), out_dir / "samples" / f"step_{tag:07d}.png", nrow=8)
        print(f"saved checkpoint + samples at step {tag:,} (sampling took {time.time() - t0:.0f} s)",
              flush=True)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"DDPM {args.image_size}x{args.image_size}: U-Net {n_params / 1e6:.1f} M weights, "
          f"{len(loader.dataset):,} images, budget {budget / 60:.0f} min, device {config['device']}")

    log_file = open(out_dir / "losses.csv", "a" if args.resume_from else "w", newline="")
    log = csv.writer(log_file)
    if not args.resume_from:
        log.writerow(["step", "loss", "minutes"])

    start = last_sample = time.time()
    first_step = step
    done = False
    while not done:
        for x0 in loader:
            x0 = x0.to(device)
            t = torch.randint(0, diffusion.T, (x0.size(0),), device=device)  # random step per face
            noise = torch.randn_like(x0)
            loss = F.mse_loss(model(diffusion.add_noise(x0, t, noise), t), noise)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1

            elapsed = time.time() - start
            log.writerow([step, f"{loss.item():.5f}", f"{elapsed / 60:.2f}"])
            if step % 100 == 0:
                speed = (step - first_step) / elapsed
                mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0
                print(f"step {step:,}  loss {loss.item():.4f}  {speed:.2f} steps/s "
                      f"({speed * args.batch_size:,.0f} img/s)  peak GPU mem {mem:.2f} GB", flush=True)
            if time.time() - last_sample > args.sample_every * 60:
                log_file.flush()
                save(step)
                last_sample = time.time()
            if elapsed > budget:
                done = True
                break

    log_file.close()
    save(step)
    print(f"finished: {step - first_step:,} steps in {(time.time() - start) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    main()
