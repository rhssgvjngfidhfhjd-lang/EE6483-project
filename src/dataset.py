"""
dataset.py - Dataset classes and DataLoader factory for Dogs vs. Cats classification.
"""

import os
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image


class DogCatDataset(Dataset):
    """
    Dataset for Dogs vs. Cats binary classification.

    Directory layout expected:
        root/dog/xxx.jpg
        root/cat/xxx.jpg
    For test mode, root/ contains images directly (no subdirs).

    Labels: dog=1, cat=0
    """

    def __init__(self, root: str, mode: str = "train", transform=None):
        """
        Args:
            root: Path to the split directory (train/val/test).
            mode: One of 'train', 'val', 'test'.
            transform: torchvision transforms to apply.
        """
        self.root = Path(root)
        self.mode = mode
        self.transform = transform
        self.samples = []  # list of (path, label)

        if mode == "test":
            # Flat directory, no labels
            for img_path in sorted(self.root.iterdir()):
                if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    self.samples.append((str(img_path), -1))
        else:
            for label_name, label_idx in [("dog", 1), ("cat", 0)]:
                class_dir = self.root / label_name
                if not class_dir.exists():
                    continue
                for img_path in sorted(class_dir.iterdir()):
                    if img_path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        self.samples.append((str(img_path), label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        if label == -1:
            # Return filename stem as id for test set
            return img, Path(path).stem
        return img, label


def get_transforms(mode: str = "train"):
    """
    Returns appropriate torchvision transforms for each split.

    ImageNet normalization stats used (models pretrained on ImageNet).
    """
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if mode == "train":
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2,
                                   saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:  # val / test
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def _prepare_train_cat(train_dir: str, val_dir: str, n_needed: int = 2000,
                        seed: int = 42):
    """
    If train/cat has fewer than n_needed images, copy images from val/cat.

    Copied images are placed under train/cat/ but val/cat/ is NOT modified
    (copies only; original val images remain).
    """
    train_cat = Path(train_dir) / "cat"
    val_cat = Path(val_dir) / "cat"
    train_cat.mkdir(parents=True, exist_ok=True)

    existing = [p for p in train_cat.iterdir()
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if len(existing) >= n_needed:
        return  # Already sufficient

    val_images = sorted([p for p in val_cat.iterdir()
                          if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    random.seed(seed)
    random.shuffle(val_images)

    needed = n_needed - len(existing)
    for src in val_images[:needed]:
        dst = train_cat / f"_from_val_{src.name}"
        if not dst.exists():
            shutil.copy2(src, dst)

    print(f"[dataset] Copied {min(needed, len(val_images))} cat images "
          f"from val → train (train/cat now has "
          f"{len(list(train_cat.iterdir()))} images).")


def build_dataloaders(
    train_dir: str,
    val_dir: str,
    test_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    seed: int = 42,
    auto_fill_train_cat: bool = True,
):
    """
    Build and return train / val / test DataLoaders.

    Args:
        train_dir: Path to datasets/train/
        val_dir:   Path to datasets/val/
        test_dir:  Path to datasets/test/
        batch_size: Mini-batch size.
        num_workers: DataLoader worker processes.
        seed: Random seed for reproducibility.
        auto_fill_train_cat: If True, copy val/cat images to train/cat when
                             train/cat is too small (< 2000 images).

    Returns:
        dict with keys 'train', 'val', 'test' mapping to DataLoader instances.
    """
    if auto_fill_train_cat:
        _prepare_train_cat(train_dir, val_dir, n_needed=2000, seed=seed)

    train_ds = DogCatDataset(train_dir, mode="train",
                              transform=get_transforms("train"))
    val_ds = DogCatDataset(val_dir, mode="val",
                            transform=get_transforms("val"))
    test_ds = DogCatDataset(test_dir, mode="test",
                             transform=get_transforms("test"))

    print(f"[dataset] train={len(train_ds)}, val={len(val_ds)}, "
          f"test={len(test_ds)}")

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, generator=g,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return {"train": train_loader, "val": val_loader, "test": test_loader}


# ---------------------------------------------------------------------------
# CIFAR-10 helpers (used in notebook 03)
# ---------------------------------------------------------------------------

def build_cifar10_dataloaders(
    data_root: str = "./data",
    batch_size: int = 64,
    num_workers: int = 4,
    imbalance_classes: list = None,
    imbalance_ratio: float = 0.2,
    use_weighted_sampler: bool = False,
    seed: int = 42,
):
    """
    Build CIFAR-10 DataLoaders, optionally simulating class imbalance.

    Args:
        data_root: Where to download/cache CIFAR-10.
        batch_size: Mini-batch size.
        imbalance_classes: List of class indices to under-sample (e.g. [0,1,2]).
        imbalance_ratio: Fraction of images to keep for imbalanced classes.
        use_weighted_sampler: If True, use WeightedRandomSampler to rebalance.
        seed: Random seed.

    Returns:
        dict with 'train' and 'test' DataLoaders, plus 'class_weights' tensor.
    """
    from torchvision.datasets import CIFAR10

    cifar_mean = [0.4914, 0.4822, 0.4465]
    cifar_std = [0.2023, 0.1994, 0.2010]

    train_tf = transforms.Compose([
        transforms.Resize(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(224, padding=4),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])

    train_full = CIFAR10(data_root, train=True, download=True, transform=train_tf)
    test_ds = CIFAR10(data_root, train=False, download=True, transform=test_tf)

    # Simulate class imbalance
    if imbalance_classes:
        random.seed(seed)
        keep_indices = []
        for idx, (_, label) in enumerate(train_full):
            if label in imbalance_classes:
                if random.random() < imbalance_ratio:
                    keep_indices.append(idx)
            else:
                keep_indices.append(idx)
        from torch.utils.data import Subset
        train_ds = Subset(train_full, keep_indices)
        labels = [train_full.targets[i] for i in keep_indices]
    else:
        train_ds = train_full
        labels = train_full.targets

    # Compute class weights for loss / sampler
    num_classes = 10
    class_counts = torch.zeros(num_classes)
    for lbl in labels:
        class_counts[lbl] += 1
    class_weights = 1.0 / class_counts.clamp(min=1)
    class_weights = class_weights / class_weights.sum() * num_classes

    sampler = None
    shuffle = True
    if use_weighted_sampler:
        sample_weights = torch.tensor([class_weights[lbl] for lbl in labels],
                                       dtype=torch.float)
        g = torch.Generator()
        g.manual_seed(seed)
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights),
                                         generator=g)
        shuffle = False

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    print(f"[cifar10] train={len(train_ds)}, test={len(test_ds)}")
    print(f"[cifar10] class counts: {class_counts.int().tolist()}")

    return {"train": train_loader, "test": test_loader,
            "class_weights": class_weights}
