"""Decode every CelebA JPEG once and save them all in one uint8 .npy file.

Decoding ~200k JPEGs every epoch is slow (~224 images/s on Windows).
After this one-off step, CelebA(cached=True) reads raw pixels from the file instead.

Run from the repo root:
    python -m src.build_cache
"""

import argparse
import time

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.data import DEFAULT_CELEBA_DIR, CelebA, cache_path


class Uint8Images(Dataset):
    """Same crop + resize as get_transform(), but kept as 0..255 bytes (1 byte per value)."""

    def __init__(self, image_dir, files, image_size, crop_size):
        self.image_dir = image_dir
        self.files = files
        self.transform = transforms.Compose([
            transforms.CenterCrop(crop_size),
            transforms.Resize(image_size),
            transforms.PILToTensor(),  # uint8 tensor, 3 x H x W
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return self.transform(Image.open(self.image_dir / self.files[i]).convert("RGB"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(DEFAULT_CELEBA_DIR))
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--crop-size", type=int, default=140)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    # All images, in CSV order: position i in the cache = row i of list_attr_celeba.csv
    celeba = CelebA(args.root, args.image_size, args.crop_size)
    loader = DataLoader(
        Uint8Images(celeba.image_dir, celeba.files, args.image_size, args.crop_size),
        batch_size=500, num_workers=args.workers, shuffle=False,
    )

    final = cache_path(args.root, args.image_size, args.crop_size)
    tmp = final.with_suffix(".tmp.npy")
    # open_memmap writes straight to disk, so the whole array never has to fit in RAM.
    out = np.lib.format.open_memmap(
        tmp, mode="w+", dtype=np.uint8,
        shape=(len(celeba), 3, args.image_size, args.image_size),
    )

    start, pos = time.time(), 0
    for batch in loader:
        out[pos:pos + len(batch)] = batch.numpy()
        pos += len(batch)
        if pos % 20_000 < 500 or pos == len(celeba):
            print(f"{pos:>7,} / {len(celeba):,}  ({pos / (time.time() - start):,.0f} img/s)", flush=True)

    out.flush()
    del out              # close the file before renaming it
    tmp.replace(final)   # only a complete file gets the final name
    print(f"saved {final} ({final.stat().st_size / 1e9:.2f} GB) in {time.time() - start:.0f} s")


# Needed on Windows: DataLoader workers start by re-importing this file,
# and this guard stops them from running main() again.
if __name__ == "__main__":
    main()
