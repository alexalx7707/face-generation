"""Generate faces with a trained DDPM and save them for FID, timing how long it takes.

Generation is DDPM's slow part (1,000 network passes per batch), so it is a separate step.

Run:  python -m src.sample_ddpm --run ddpm-64 --n 2000
Writes outputs/<run>/generated_<n>.npy (uint8 images, N x 3 x H x W),
       outputs/<run>/generated_grid.png and outputs/<run>/sampling.json
"""
import argparse
import json
import time

import numpy as np
import torch
from torchvision.utils import save_image

from src.data import ROOT, denormalize
from src.ddpm import Diffusion, UNet


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="ddpm-64")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=250)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "outputs" / args.run
    model = UNet().to(device)
    model.load_state_dict(torch.load(out_dir / "unet.pt", map_location=device))
    model.eval()
    diffusion = Diffusion(device=device)

    batches, start = [], time.time()
    for i in range(0, args.n, args.batch_size):
        images = diffusion.sample(model, min(args.batch_size, args.n - i), args.image_size, device)
        batches.append((denormalize(images) * 255).round().to(torch.uint8).cpu())
        print(f"{i + len(batches[-1]):,}/{args.n:,} faces, {(time.time() - start) / 60:.1f} min", flush=True)
    seconds = time.time() - start

    images = torch.cat(batches)
    np.save(out_dir / f"generated_{args.n}.npy", images.numpy())
    save_image(images[:64].float() / 255, out_dir / "generated_grid.png", nrow=8)
    info = {"n": args.n, "batch_size": args.batch_size, "minutes": round(seconds / 60, 2),
            "seconds_per_face": round(seconds / args.n, 3),
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    (out_dir / "sampling.json").write_text(json.dumps(info, indent=2))
    print(f"done: {args.n:,} faces in {seconds / 60:.1f} min ({seconds / args.n:.2f} s per face)")


if __name__ == "__main__":
    main()
