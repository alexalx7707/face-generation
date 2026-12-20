"""Train a smile classifier on real CelebA faces (needed for extension 2, smile arithmetic).

Generated faces have no labels, so we teach a network to answer "is this face smiling?"
using CelebA's human-made `Smiling` attribute, then use it to sort generated faces.
The network is the DCGAN Discriminator itself: same layers, but trained to answer
"smiling?" instead of "real?".

Run:  python -m src.train_classifier [--epochs 2]
Writes outputs/smile-classifier/classifier.pt and metrics.json
"""
import argparse
import json
import time

import torch
import torch.nn as nn

from src.data import ROOT, get_dataloader
from src.models import Discriminator, init_weights


def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x.to(device)) > 0  # score > 0  <=>  probability > 0.5
            correct += (pred == y.view(-1).to(device).bool()).sum().item()
            total += y.size(0)
    model.train()
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = ROOT / "outputs" / "smile-classifier"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Train on the official train split, measure on the test split (faces it never saw).
    train = get_dataloader(args.batch_size, cached=True, split="train", attributes=["Smiling"])
    test = get_dataloader(500, shuffle=False, cached=True, split="test", attributes=["Smiling"])

    model = Discriminator(use_batchnorm=True).to(device)
    model.apply(init_weights)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()

    start = time.time()
    for epoch in range(1, args.epochs + 1):
        for i, (x, y) in enumerate(train, 1):
            loss = bce(model(x.to(device)), y.view(-1).to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if i % 200 == 0:
                print(f"epoch {epoch} step {i}/{len(train)}  loss {loss.item():.3f}", flush=True)
        acc = accuracy(model, test, device)
        print(f"epoch {epoch} done ({(time.time() - start) / 60:.1f} min): test accuracy {acc:.1%}",
              flush=True)

    torch.save(model.state_dict(), out_dir / "classifier.pt")
    metrics = vars(args) | {"test_accuracy": round(acc, 4),
                            "minutes": round((time.time() - start) / 60, 1)}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("saved", out_dir)


if __name__ == "__main__":
    main()
