from __future__ import annotations

import argparse
from pathlib import Path

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader

from src.data.dataset import ImageBinaryDataset, TransformConfig, build_transforms
from src.train.lightning_module import DeepfakeLightningModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train hybrid diffusion deepfake detector")
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--val-csv", type=Path, required=True)
    parser.add_argument("--root-dir", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--precision", type=str, default="16-mixed")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/checkpoints"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ImageBinaryDataset(
        csv_path=args.train_csv,
        root_dir=args.root_dir,
        transform=build_transforms(TransformConfig(image_size=args.image_size, train=True)),
    )
    val_ds = ImageBinaryDataset(
        csv_path=args.val_csv,
        root_dir=args.root_dir,
        transform=build_transforms(TransformConfig(image_size=args.image_size, train=False)),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = DeepfakeLightningModule(lr=args.lr, weight_decay=args.weight_decay)
    checkpoint_cb = ModelCheckpoint(
        dirpath=args.output_dir,
        monitor="val/auc",
        mode="max",
        save_top_k=1,
        filename="hybrid-{epoch:02d}-{val_auc:.4f}",
        auto_insert_metric_name=False,
    )

    trainer = L.Trainer(
        max_epochs=args.max_epochs,
        accelerator="auto",
        devices="auto",
        precision=args.precision,
        callbacks=[checkpoint_cb],
        log_every_n_steps=10,
    )
    trainer.fit(model, train_loader, val_loader)


if __name__ == "__main__":
    main()
