from __future__ import annotations

import lightning as L
import torch
from sklearn.metrics import roc_auc_score

from src.models.hybrid_detector import HybridDetector


class DeepfakeLightningModule(L.LightningModule):
    def __init__(self, lr: float = 1e-3, weight_decay: float = 1e-4) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = HybridDetector()
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.val_logits: list[torch.Tensor] = []
        self.val_targets: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.log("val/loss", loss, prog_bar=True, on_epoch=True)

        self.val_logits.append(logits.detach().cpu())
        self.val_targets.append(y.detach().cpu())

    def on_validation_epoch_end(self) -> None:
        if not self.val_logits:
            return
        logits = torch.cat(self.val_logits)
        targets = torch.cat(self.val_targets)
        probs = torch.sigmoid(logits).numpy()
        y_true = targets.numpy()
        if len(set(y_true.tolist())) > 1:
            auc = roc_auc_score(y_true, probs)
            self.log("val/auc", auc, prog_bar=True)
        self.val_logits.clear()
        self.val_targets.clear()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}
