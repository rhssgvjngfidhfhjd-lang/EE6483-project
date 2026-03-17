# EE6483 Mini Project — Option 2: Image Classification

Dogs vs. Cats binary classification + CIFAR-10 multi-class extension.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train ResNet-18 (default)
python src/train.py

# Train CustomCNN baseline
python src/train.py --model custom_cnn

# Generate submission.csv
python src/predict.py
```

## Project Structure

```
Simple_project/
├── datasets/
│   ├── train/dog/    # ~2677 images
│   ├── train/cat/    # auto-filled from val/cat if needed
│   ├── val/dog/      # 2500 images
│   ├── val/cat/      # 2500 images
│   └── test/         # 500 images (unlabeled)
├── src/
│   ├── dataset.py    # DogCatDataset, build_dataloaders, build_cifar10_dataloaders
│   ├── models.py     # CustomCNN, ResNetClassifier, get_model()
│   ├── train.py      # Trainer class + CLI entry-point
│   ├── predict.py    # Inference → results/submission.csv
│   └── utils.py      # Visualization & metrics
├── notebooks/
│   ├── 01_EDA.ipynb              # Data exploration
│   ├── 02_Dogs_vs_Cats.ipynb     # Main task experiments
│   └── 03_CIFAR10.ipynb          # CIFAR-10 imbalance extension
├── checkpoints/      # Saved model weights (.pth)
├── results/          # Plots + submission.csv
└── requirements.txt
```

## Training Arguments

| Argument | Default | Description |
|---|---|---|
| `--model` | `resnet18` | `custom_cnn`, `resnet18`, `resnet34`, `resnet50` |
| `--epochs` | `20` | Max training epochs |
| `--lr` | `1e-4` | Learning rate |
| `--batch_size` | `32` | Mini-batch size |
| `--patience` | `5` | Early-stopping patience |
| `--seed` | `42` | Random seed |
| `--freeze_backbone` | `False` | Freeze ResNet backbone (only train FC) |

## Checkpoints

Best checkpoint saved to `checkpoints/<model>_best.pth` after each improvement.

## Submission Format

`results/submission.csv` columns:
- `id`: image filename stem (e.g. `100`)
- `label`: `1` = dog, `0` = cat

## Labels

- Dog = **1**
- Cat = **0**
- Loss: `BCEWithLogitsLoss` (binary), `CrossEntropyLoss` (CIFAR-10)
- Optimizer: `AdamW` (lr=1e-4, weight_decay=1e-4)
- Scheduler: `CosineAnnealingLR`
