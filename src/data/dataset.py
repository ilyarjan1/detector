from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


@dataclass
class TransformConfig:
    image_size: int = 256
    train: bool = True


def build_transforms(cfg: TransformConfig) -> transforms.Compose:
    if cfg.train:
        return transforms.Compose(
            [
                transforms.Resize((cfg.image_size, cfg.image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize((cfg.image_size, cfg.image_size)),
            transforms.ToTensor(),
        ]
    )


class ImageBinaryDataset(Dataset):
    """Dataset backed by a CSV with columns: path,label."""

    def __init__(
        self,
        csv_path: str | Path,
        root_dir: Optional[str | Path] = None,
        transform: Optional[transforms.Compose] = None,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        required_columns = {"path", "label"}
        missing = required_columns.difference(self.df.columns)
        if missing:
            raise ValueError(f"Missing required columns in {csv_path}: {missing}")

        self.root_dir = Path(root_dir) if root_dir else None
        self.transform = transform or build_transforms(TransformConfig())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = Path(row["path"])
        if self.root_dir is not None and not img_path.is_absolute():
            img_path = self.root_dir / img_path

        image = Image.open(img_path).convert("RGB")
        x = self.transform(image)
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y
