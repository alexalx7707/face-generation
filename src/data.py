"""CelebA loading and preprocessing.

Every model in this project (DCGAN, WGAN-GP, DDPM, the smile classifier)
gets its images from here, so they all see exactly the same data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Repo root = the folder above src/. Paths are built from it so the code works
# no matter which folder you run it from (terminal, notebooks/, Kaggle).
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CELEBA_DIR = ROOT / "data" / "celeba"

# Values in list_eval_partition.csv
SPLITS = {"train": 0, "valid": 1, "test": 2}


def get_transform(image_size: int = 64, crop_size: int = 140) -> transforms.Compose:
    """Turn a 178x218 CelebA photo into a model-ready tensor.

    1. CenterCrop(140): keep the middle 140x140 square, so the face fills the
       frame and most of the background is dropped.
    2. Resize(64): shrink to 64x64, the resolution the GANs work at.
    3. ToTensor(): PIL image (H x W x 3, ints 0..255) -> tensor
       (3 x H x W, floats 0..1). PyTorch puts the colour channels first.
    4. Normalize(0.5, 0.5): (x - 0.5) / 0.5 maps 0..1 to -1..1, the same
       range as the generator's tanh output.
    """
    return transforms.Compose([
        transforms.CenterCrop(crop_size),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def cache_path(root: str | Path, image_size: int, crop_size: int) -> Path:
    """Where the pre-decoded images for these settings live."""
    return Path(root) / f"celeba_{image_size}_crop{crop_size}.npy"


def denormalize(x: torch.Tensor) -> torch.Tensor:
    """Undo Normalize: -1..1 back to 0..1, for displaying or saving images."""
    return (x.clamp(-1, 1) + 1) / 2


class CelebA(Dataset):
    """CelebA as a PyTorch Dataset.

    A Dataset only needs __len__ (how many items) and __getitem__ (item i).
    The DataLoader calls these to build batches.

    Args:
        root: folder containing img_align_celeba/ and the CSV files.
        image_size, crop_size: passed to get_transform().
        split: "train", "valid", "test" or None for all 202,599 images.
        attributes: attribute names to return as labels, e.g. ["Smiling"].
            None -> return images only (all the GANs need).
        limit: keep only the first N images, for quick tests.
        cached: read pixels from the .npy file made by build_cache.py
            instead of decoding JPEGs. Much faster; same images.
    """

    def __init__(
        self,
        root: str | Path = DEFAULT_CELEBA_DIR,
        image_size: int = 64,
        crop_size: int = 140,
        split: str | None = None,
        attributes: list[str] | None = None,
        limit: int | None = None,
        cached: bool = False,
    ):
        root = Path(root)
        # Kaggle's zip nests the folder twice.
        self.image_dir = root / "img_align_celeba" / "img_align_celeba"
        self.transform = get_transform(image_size, crop_size)
        self.attributes = attributes

        table = pd.read_csv(root / "list_attr_celeba.csv")
        if split is not None:
            partition = pd.read_csv(root / "list_eval_partition.csv")
            table = table.merge(partition, on="image_id")
            table = table[table["partition"] == SPLITS[split]]
        if limit is not None:
            table = table.head(limit)

        self.files = table["image_id"].tolist()
        # Row numbers in the full CSV = positions in the cache file.
        self.rows = table.index.to_numpy()
        if attributes:
            # CSV uses 1 / -1; convert to 1 / 0, the usual form for labels.
            self.labels = torch.tensor((table[attributes].values == 1), dtype=torch.float32)

        self.cache_file = cache_path(root, image_size, crop_size) if cached else None
        if cached and not self.cache_file.exists():
            raise FileNotFoundError(f"{self.cache_file} not found - run: python -m src.build_cache")
        self._cache = None  # opened on first use, see _image_from_cache

    def __len__(self) -> int:
        return len(self.files)

    def _image_from_cache(self, i: int) -> torch.Tensor:
        # mmap_mode="r": the 2.5 GB file is not read into RAM; the OS pages in
        # only the images we touch. Opened lazily so each DataLoader worker
        # process opens its own handle instead of receiving a copy of the array.
        if self._cache is None:
            self._cache = np.load(self.cache_file, mmap_mode="r")
        pixels = torch.from_numpy(np.array(self._cache[self.rows[i]]))  # uint8, 3x64x64
        return pixels.float() / 127.5 - 1  # 0..255 -> -1..1, same as Normalize(0.5, 0.5)

    def __getitem__(self, i: int):
        if self.cache_file is not None:
            x = self._image_from_cache(i)
        else:
            image = Image.open(self.image_dir / self.files[i]).convert("RGB")
            x = self.transform(image)
        if self.attributes:
            return x, self.labels[i]
        return x


def get_dataloader(
    batch_size: int = 128,
    num_workers: int = 0,
    shuffle: bool = True,
    **dataset_kwargs,
) -> DataLoader:
    """Wrap CelebA in a DataLoader: batching, shuffling, parallel loading.

    num_workers: separate processes that read and preprocess images while the
        GPU trains on the previous batch. 0 = load in the main process, which
        is fast enough with cached=True (~17k images/s).
    drop_last: skip the final, smaller batch so every batch has the same size
        (simpler for the GAN losses).
    persistent_workers: keep worker processes alive between epochs. On
        Windows, starting them is slow.
    **dataset_kwargs: passed to CelebA (split, limit, attributes, ...).
    """
    dataset = CelebA(**dataset_kwargs)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
