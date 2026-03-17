"""
utils.py - Visualization and metrics utilities.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: Dict[str, List[float]],
    model_name: str = "Model",
    save_path: Optional[str] = None,
):
    """
    Plot loss and accuracy curves from a training history dict.

    Args:
        history: Dict with keys 'train_loss', 'val_loss', 'train_acc', 'val_acc'.
        model_name: Used in the figure title.
        save_path: If provided, save figure to this path.
    """
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Val")
    axes[0].set_title(f"{model_name} - Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Val")
    axes[1].set_title(f"{model_name} - Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Saved training curves → {save_path}")
    plt.show()


def compare_training_curves(
    histories: Dict[str, Dict],
    save_path: Optional[str] = None,
):
    """
    Overlay val accuracy curves for multiple models on a single plot.

    Args:
        histories: Dict mapping model_name → history dict.
        save_path: Optional file path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for name, h in histories.items():
        epochs = range(1, len(h["val_loss"]) + 1)
        axes[0].plot(epochs, h["val_loss"], label=name)
        axes[1].plot(epochs, h["val_acc"], label=name)

    axes[0].set_title("Validation Loss Comparison")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Validation Accuracy Comparison")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = None,
    threshold: float = 0.5,
    class_names: List[str] = None,
):
    """
    Compute accuracy, confusion matrix, and classification report.

    Args:
        model: Trained model (binary classifier with BCEWithLogitsLoss head).
        loader: Validation DataLoader.
        device: Inference device.
        threshold: Decision threshold.
        class_names: List of class names, e.g. ['cat', 'dog'].

    Returns:
        Dict with 'accuracy', 'confusion_matrix', 'report', 'all_preds', 'all_labels'.
    """
    if device is None:
        device = next(model.parameters()).device
    if class_names is None:
        class_names = ["cat", "dog"]

    model.eval()
    all_preds, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            logits = model(imgs).squeeze(1)
            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).long().cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    acc = sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds,
                                    target_names=class_names)

    print(f"Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(report)

    return {
        "accuracy": acc,
        "confusion_matrix": cm,
        "report": report,
        "all_preds": all_preds,
        "all_labels": all_labels,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str] = None,
    save_path: Optional[str] = None,
):
    """Plot a confusion matrix as a heatmap."""
    if class_names is None:
        class_names = ["cat", "dog"]

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


# ---------------------------------------------------------------------------
# Prediction visualization
# ---------------------------------------------------------------------------

def _denormalize(tensor: torch.Tensor) -> np.ndarray:
    """Reverse ImageNet normalization for display."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = img * std + mean
    return np.clip(img, 0, 1)


def show_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device = None,
    n: int = 16,
    class_names: List[str] = None,
    threshold: float = 0.5,
    only_errors: bool = False,
    save_path: Optional[str] = None,
):
    """
    Display a grid of images with true and predicted labels.

    Args:
        model: Trained model.
        loader: DataLoader (val or test).
        device: Inference device.
        n: Number of images to display.
        class_names: e.g. ['cat', 'dog'].
        threshold: Decision threshold.
        only_errors: If True, show only misclassified samples.
        save_path: Optional path to save the figure.
    """
    if device is None:
        device = next(model.parameters()).device
    if class_names is None:
        class_names = ["cat", "dog"]

    model.eval()
    imgs_show, preds_show, labels_show = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs_dev = imgs.to(device)
            logits = model(imgs_dev).squeeze(1)
            probs = torch.sigmoid(logits)
            batch_preds = (probs >= threshold).long().cpu()

            for img, pred, label in zip(imgs, batch_preds, labels):
                if only_errors and pred.item() == label.item():
                    continue
                imgs_show.append(img)
                preds_show.append(pred.item())
                labels_show.append(label.item())
                if len(imgs_show) >= n:
                    break
            if len(imgs_show) >= n:
                break

    if not imgs_show:
        print("[utils] No samples to display.")
        return

    cols = min(8, len(imgs_show))
    rows = (len(imgs_show) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.array(axes).flatten()

    for ax, img, pred, label in zip(axes, imgs_show, preds_show, labels_show):
        ax.imshow(_denormalize(img))
        correct = pred == label
        color = "green" if correct else "red"
        ax.set_title(
            f"T:{class_names[label]}\nP:{class_names[pred]}",
            fontsize=8, color=color,
        )
        ax.axis("off")

    for ax in axes[len(imgs_show):]:
        ax.axis("off")

    title = "Misclassified Samples" if only_errors else "Predictions"
    fig.suptitle(title, fontsize=12, y=1.01)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[utils] Saved prediction grid → {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Dataset sample visualization
# ---------------------------------------------------------------------------

def show_samples(
    loader: DataLoader,
    class_names: List[str] = None,
    n: int = 16,
    save_path: Optional[str] = None,
):
    """Display a random batch of labeled images from a DataLoader."""
    if class_names is None:
        class_names = ["cat", "dog"]

    imgs, labels = next(iter(loader))
    imgs = imgs[:n]
    labels = labels[:n]

    cols = min(8, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.5, rows * 2.5))
    axes = np.array(axes).flatten()

    for ax, img, label in zip(axes, imgs, labels):
        ax.imshow(_denormalize(img))
        ax.set_title(class_names[label.item()], fontsize=9)
        ax.axis("off")

    for ax in axes[n:]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
