"""Extension 2: attribute arithmetic - find a "smile direction" in latent space and add it to faces.

1. Generate many faces from random recipes z and let the smile classifier sort them.
2. smile direction = average z of confidently smiling faces - average z of confidently non-smiling ones.
   (Everything else - hair, age, background - averages out; only the smile difference remains.)
3. Add the direction to new recipes: z + alpha * direction, for alpha from -1 (less smile) to +2.
4. Check with the classifier how many faces smile before and after.

Needs: a trained generator (outputs/<run>) and the classifier (python -m src.train_classifier).
Run:  python -m src.smile_arithmetic [--run wgan-gp]
Writes outputs/figures/smile_<run>.png and smile_<run>.json
"""
import argparse
import json

import torch
from torchvision.utils import save_image

from src.data import ROOT, denormalize
from src.models import Z_DIM, Discriminator, Generator

ALPHAS = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]  # columns of the figure; 0 = the original face


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="wgan-gp", help="which trained generator (outputs/<run>)")
    p.add_argument("--n", type=int, default=10_000, help="faces used to find the direction")
    p.add_argument("--threshold", type=float, default=0.9, help="classifier confidence needed")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = ROOT / "outputs"
    G = Generator().to(device)
    G.load_state_dict(torch.load(out / args.run / "generator.pt", map_location=device))
    C = Discriminator(use_batchnorm=True).to(device)
    C.load_state_dict(torch.load(out / "smile-classifier" / "classifier.pt", map_location=device))
    G.eval()
    C.eval()

    @torch.no_grad()
    def smile_prob(z):
        """Classifier's probability that each recipe's face is smiling (batches of 500)."""
        return torch.cat([torch.sigmoid(C(G(chunk))) for chunk in z.split(500)])

    torch.manual_seed(args.seed)

    # 1-2. Sort random faces, average the recipes of each group, take the difference.
    z = torch.randn(args.n, Z_DIM, device=device)
    prob = smile_prob(z)
    smiling = z[prob > args.threshold]
    neutral = z[prob < 1 - args.threshold]
    direction = smiling.mean(dim=0) - neutral.mean(dim=0)
    print(f"{len(smiling):,} confidently smiling, {len(neutral):,} confidently not smiling "
          f"(of {args.n:,}); direction length {direction.norm():.2f}")

    # 3. Figure: 8 new faces (rows), each moved along the direction (columns).
    faces = torch.randn(8, Z_DIM, device=device)
    grid = torch.stack([faces + a * direction for a in ALPHAS], dim=1).reshape(-1, Z_DIM)
    with torch.no_grad():
        images = G(grid)
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    save_image(denormalize(images), fig_dir / f"smile_{args.run}.png", nrow=len(ALPHAS))

    # 4. Measure: share of 1,000 new faces the classifier calls smiling, before and after.
    test = torch.randn(1000, Z_DIM, device=device)
    results = {a: (smile_prob(test + a * direction) > 0.5).float().mean().item() for a in ALPHAS}
    for a, share in results.items():
        print(f"alpha {a:+.1f}: {share:.1%} smiling")

    summary = {"run": args.run, "n": args.n, "threshold": args.threshold, "seed": args.seed,
               "n_smiling": len(smiling), "n_neutral": len(neutral),
               "direction_length": round(direction.norm().item(), 3),
               "share_smiling_by_alpha": {str(a): round(s, 4) for a, s in results.items()}}
    (fig_dir / f"smile_{args.run}.json").write_text(json.dumps(summary, indent=2))
    print("saved", fig_dir / f"smile_{args.run}.png")


if __name__ == "__main__":
    main()
