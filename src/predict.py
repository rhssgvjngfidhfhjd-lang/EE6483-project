"""
predict.py - Generate submission.csv from the best checkpoint.

Usage:
    python src/predict.py                             # uses resnet18_best.pth
    python src/predict.py --model custom_cnn          # uses custom_cnn_best.pth
    python src/predict.py --checkpoint path/to/ckpt.pth --model resnet18
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from dataset import DogCatDataset, get_transforms
from models import get_model
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="Generate submission.csv")
    parser.add_argument("--model", default="resnet18",
                        choices=["custom_cnn", "resnet18", "resnet34", "resnet50"])
    parser.add_argument("--checkpoint", default=None,
                        help="Path to .pth checkpoint. Defaults to "
                             "checkpoints/<model>_best.pth")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Decision threshold for dog (1) vs cat (0)")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--data_root", default=None,
        help="Root containing test/ dir. Defaults to datasets/ in project root."
    )
    parser.add_argument("--output", default=None,
                        help="Output CSV path. Defaults to results/submission.csv")
    return parser.parse_args()


def predict(
    model_name: str = "resnet18",
    checkpoint_path: str = None,
    test_dir: str = None,
    output_path: str = None,
    threshold: float = 0.5,
    batch_size: int = 32,
    num_workers: int = 4,
    device: str = None,
):
    """
    Run inference on the test set and write submission CSV.

    Returns:
        Path to the written CSV file.
    """
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Resolve paths
    if test_dir is None:
        test_dir = str(project_root / "datasets" / "test")
    if checkpoint_path is None:
        checkpoint_path = str(project_root / "checkpoints" / f"{model_name}_best.pth")
    if output_path is None:
        output_path = str(project_root / "results" / "submission.csv")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    print(f"[predict] Device: {device}")

    # Load model
    model = get_model(model_name, num_classes=1, pretrained=False)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    print(f"[predict] Loaded checkpoint: {checkpoint_path} "
          f"(epoch={ckpt.get('epoch', '?')}, "
          f"val_acc={ckpt.get('val_acc', '?'):.4f})")

    # Dataset / loader
    test_ds = DogCatDataset(test_dir, mode="test",
                             transform=get_transforms("test"))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    print(f"[predict] Test set size: {len(test_ds)}")

    # Inference
    ids, predictions = [], []
    with torch.no_grad():
        for imgs, img_ids in test_loader:
            imgs = imgs.to(device, non_blocking=True)
            logits = model(imgs).squeeze(1)          # (B,)
            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).long()

            if isinstance(img_ids, torch.Tensor):
                img_ids = img_ids.tolist()
            ids.extend(img_ids)
            predictions.extend(preds.cpu().tolist())

    # Write CSV
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "label"])
        for img_id, label in zip(ids, predictions):
            writer.writerow([img_id, label])

    n_dogs = sum(predictions)
    n_cats = len(predictions) - n_dogs
    print(f"[predict] Wrote {len(predictions)} predictions → {output_path}")
    print(f"[predict] Dogs (1): {n_dogs}, Cats (0): {n_cats}")
    return output_path


def main():
    args = parse_args()
    project_root = Path(__file__).parent.parent
    test_dir = (Path(args.data_root) / "test") if args.data_root else None
    predict(
        model_name=args.model,
        checkpoint_path=args.checkpoint,
        test_dir=test_dir,
        output_path=args.output,
        threshold=args.threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
