"""Validated Kaggle CIFAR-10 CSV dataset and reproducible index splits."""

import csv
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset

from models import CIFAR10_CLASSES


class CSVDataset(Dataset):
    def __init__(self, root, transform):
        self.root = Path(root)
        self.transform = transform
        with (self.root / "trainLabels.csv").open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not {"id", "label"}.issubset(reader.fieldnames or []):
                raise ValueError("trainLabels.csv requires id and label columns")
            rows = list(reader)
        if not rows or sorted({r["label"] for r in rows}) != CIFAR10_CLASSES:
            raise ValueError("Expected the ten CIFAR-10 class names")
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate image IDs")
        if any(not row["id"].isdigit() for row in rows):
            raise ValueError("Image IDs must be numeric")
        self.classes = list(CIFAR10_CLASSES)
        mapping = {name: index for index, name in enumerate(self.classes)}
        self.samples = [
            (self.root / "train" / "train" / f"{row['id']}.png", mapping[row["label"]])
            for row in rows
        ]
        missing = [path for path, _ in self.samples if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} training images missing; check train/train/<id>.png")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
        return self.transform(image), label


def split_indices(count, seed=42, quick=False):
    if count < 10:
        raise ValueError("At least ten images are required")
    order = torch.randperm(count, generator=torch.Generator().manual_seed(seed)).tolist()
    train_end, valid_end = int(count * 0.7), int(count * 0.8)
    train_ids, valid_ids, test_ids = order[:train_end], order[train_end:valid_end], order[valid_end:]
    if quick:
        train_ids, valid_ids, test_ids = train_ids[:2000], valid_ids[:500], test_ids[:500]
    return train_ids, valid_ids, test_ids
