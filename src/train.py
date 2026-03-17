"""
train.py - Trainer class and entry-point for Dogs vs. Cats training.

Usage:
    python src/train.py                        # train ResNet-18 (default)
    python src/train.py --model custom_cnn     # train CustomCNN
    python src/train.py --model resnet18 --epochs 30 --lr 5e-5
"""

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Project imports
import sys
sys.path.insert(0, str(Path(__file__).parent))
from dataset import build_dataloaders
from models import get_model


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Trainer for binary image classification using BCEWithLogitsLoss.

    Checkpoints are saved to `checkpoint_dir/best_model.pth`.
    Training history (loss, accuracy per epoch) is stored in self.history.
    """

    def __init__(
        self,
        model: nn.Module,
        dataloaders: dict,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs: int = 20,
        patience: int = 5,
        checkpoint_dir: str = "checkpoints",
        device: str = None,
        model_name: str = "model",
    ):
        self.model = model
        self.loaders = dataloaders
        self.epochs = epochs
        self.patience = patience
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.model_name = model_name

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        print(f"[trainer] Using device: {self.device}")
        self.model = self.model.to(self.device)

        self.criterion = nn.BCEWithLogitsLoss()
        self.optimizer = AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        self.scheduler = CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=lr * 0.01
        )

        self.scaler = GradScaler(enabled=torch.cuda.is_available())

        self.history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
        }
        self.best_val_acc = 0.0
        self._no_improve = 0

    # ------------------------------------------------------------------
    # Single epoch helpers
    # ------------------------------------------------------------------

    def _run_epoch(self, loader, training: bool):
        self.model.train(training)
        total_loss, correct, total = 0.0, 0, 0

        with torch.set_grad_enabled(training):
            for imgs, labels in loader:
                imgs = imgs.to(self.device, non_blocking=True)
                labels = labels.float().to(self.device, non_blocking=True)

                with autocast(enabled=torch.cuda.is_available()):
                    logits = self.model(imgs).squeeze(1)   # (B,)
                    loss = self.criterion(logits, labels)

                if training:
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total_loss += loss.item() * imgs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).long()
                correct += (preds == labels.long()).sum().item()
                total += imgs.size(0)

        return total_loss / total, correct / total

    def train_epoch(self):
        return self._run_epoch(self.loaders["train"], training=True)

    def val_epoch(self):
        return self._run_epoch(self.loaders["val"], training=False)

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(self):
        print(f"\n{'='*60}")
        print(f"  Training {self.model_name} for {self.epochs} epochs")
        print(f"  Early-stop patience: {self.patience}")
        print(f"{'='*60}\n")

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = self.train_epoch()
            va_loss, va_acc = self.val_epoch()
            self.scheduler.step()
            elapsed = time.time() - t0

            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(va_loss)
            self.history["val_acc"].append(va_acc)

            improved = ""
            if va_acc > self.best_val_acc:
                self.best_val_acc = va_acc
                self._no_improve = 0
                self._save_checkpoint(epoch, va_acc)
                improved = " ← best"
            else:
                self._no_improve += 1

            print(
                f"Epoch {epoch:3d}/{self.epochs} | "
                f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
                f"{elapsed:.1f}s{improved}"
            )

            if self._no_improve >= self.patience:
                print(f"\n[trainer] Early stopping after {epoch} epochs "
                      f"(best val acc: {self.best_val_acc:.4f})")
                break

        print(f"\n[trainer] Training complete. Best val acc: {self.best_val_acc:.4f}")
        print(f"[trainer] Checkpoint saved to: "
              f"{self.checkpoint_dir / (self.model_name + '_best.pth')}")
        return self.history

    def _save_checkpoint(self, epoch: int, val_acc: float):
        ckpt_path = self.checkpoint_dir / f"{self.model_name}_best.pth"
        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "val_acc": val_acc,
        }, ckpt_path)

    def load_best(self):
        """Load the best checkpoint back into self.model."""
        ckpt_path = self.checkpoint_dir / f"{self.model_name}_best.pth"
        ckpt = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        print(f"[trainer] Loaded best checkpoint (epoch={ckpt['epoch']}, "
              f"val_acc={ckpt['val_acc']:.4f})")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train Dogs vs. Cats classifier")
    parser.add_argument("--model", default="resnet18",
                        choices=["custom_cnn", "resnet18", "resnet34", "resnet50"],
                        help="Model architecture")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--freeze_backbone", action="store_true", default=False,
                        help="Freeze backbone; only train the FC head")
    parser.add_argument(
        "--data_root", default=None,
        help="Root containing train/val/test dirs. Defaults to datasets/ "
             "relative to this script's parent directory."
    )
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    # Resolve paths
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    data_root = Path(args.data_root) if args.data_root else project_root / "datasets"

    train_dir = str(data_root / "train")
    val_dir = str(data_root / "val")
    test_dir = str(data_root / "test")

    # Build dataloaders
    loaders = build_dataloaders(
        train_dir, val_dir, test_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Build model
    model = get_model(
        args.model,
        num_classes=1,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
    )

    # Count trainable params
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[main] Model: {args.model} | Trainable params: {trainable:,}")

    # Train
    checkpoint_dir = str(project_root / "checkpoints")
    trainer = Trainer(
        model=model,
        dataloaders=loaders,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        checkpoint_dir=checkpoint_dir,
        model_name=args.model,
    )
    history = trainer.fit()

    # Save history
    import json
    hist_path = project_root / "checkpoints" / f"{args.model}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[main] Training history saved to {hist_path}")

    # Plot training curves
    from utils import plot_training_curves
    results_dir = project_root / "results"
    results_dir.mkdir(exist_ok=True)
    curve_path = str(results_dir / f"{args.model}_curves.png")
    plot_training_curves(history, model_name=args.model, save_path=curve_path)
    print(f"[main] Training curves saved to {curve_path}")


if __name__ == "__main__":
    main()
