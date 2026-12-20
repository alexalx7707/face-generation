"""Extension 1: latent-space interpolation - morphing one generated face into another.

Each face comes from 100 random numbers z (its "recipe"). We pick two recipes A and B,
build in-between recipes, and let the generator draw each one. Two ways to walk from A to B:
    lerp  - straight line:  (1 - t)·A + t·B
    slerp - along the sphere that random 100-number vectors live on (their length stays ≈ 10)

Run:  python -m src.interpolate [--run wgan-gp] [--pairs 8] [--steps 10]
Writes outputs/figures/interpolation_<method>_<run>.png (one row per pair, A on the left, B on the right)
"""
import argparse

import torch
from torchvision.utils import save_image

from src.data import ROOT, denormalize
from src.models import Z_DIM, Generator


def lerp(a, b, t):
    return (1 - t) * a + t * b


def slerp(a, b, t):
    # Angle between the two vectors, then rotate from a towards b by the fraction t of that angle.
    cos = (a / a.norm(dim=1, keepdim=True) * b / b.norm(dim=1, keepdim=True)).sum(dim=1, keepdim=True)
    omega = torch.acos(cos.clamp(-1, 1))
    return (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="wgan-gp", help="which trained generator (outputs/<run>)")
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--steps", type=int, default=10, help="faces per row, including A and B")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    G = Generator().to(device)
    G.load_state_dict(torch.load(ROOT / "outputs" / args.run / "generator.pt", map_location=device))
    G.eval()

    torch.manual_seed(args.seed)
    a = torch.randn(args.pairs, Z_DIM, device=device)  # start faces
    b = torch.randn(args.pairs, Z_DIM, device=device)  # end faces
    ts = torch.linspace(0, 1, args.steps, device=device)

    out_dir = ROOT / "outputs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, walk in [("lerp", lerp), ("slerp", slerp)]:
        z = torch.stack([walk(a, b, t) for t in ts], dim=1)  # [pairs, steps, 100]
        lengths = z.norm(dim=2).mean(dim=0)                  # average length at each step
        print(f"{name:5s} recipe length along the path: "
              + " ".join(f"{v:.1f}" for v in lengths.tolist()))
        with torch.no_grad():
            images = G(z.reshape(-1, Z_DIM))
        path = out_dir / f"interpolation_{name}_{args.run}.png"
        save_image(denormalize(images), path, nrow=args.steps)
        print("saved", path)


if __name__ == "__main__":
    main()
