"""
models.py - Model definitions for Dogs vs. Cats and CIFAR-10 classification.
"""

import torch
import torch.nn as nn
from torchvision import models


# ---------------------------------------------------------------------------
# Custom CNN
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv → BN → ReLU → MaxPool block."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2, 2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    """
    4-layer CNN for binary classification (dog=1 / cat=0).

    Input:  (B, 3, 224, 224)
    Output: (B, num_classes)  — raw logits (no sigmoid/softmax)
    """

    def __init__(self, num_classes: int = 1, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32),        # → (B, 32, 112, 112)
            ConvBlock(32, 64),       # → (B, 64,  56,  56)
            ConvBlock(64, 128),      # → (B, 128, 28,  28)
            ConvBlock(128, 256),     # → (B, 256, 14,  14)
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))   # → (B, 256, 4, 4)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# ResNet Transfer Learning Classifier
# ---------------------------------------------------------------------------

class ResNetClassifier(nn.Module):
    """
    ResNet backbone with a custom classification head.

    Supports resnet18, resnet34, resnet50 (and other torchvision ResNets).
    The final FC layer is replaced; all other layers can be fine-tuned or frozen.
    """

    def __init__(
        self,
        backbone: str = "resnet18",
        num_classes: int = 1,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        weights_enum = {
            "resnet18": models.ResNet18_Weights.DEFAULT,
            "resnet34": models.ResNet34_Weights.DEFAULT,
            "resnet50": models.ResNet50_Weights.DEFAULT,
        }
        weights = weights_enum.get(backbone) if pretrained else None
        constructor = getattr(models, backbone)
        base = constructor(weights=weights)

        # Replace final FC
        in_features = base.fc.in_features
        base.fc = nn.Linear(in_features, num_classes)
        self.model = base

        if freeze_backbone:
            for name, param in self.model.named_parameters():
                if "fc" not in name:
                    param.requires_grad = False

    def forward(self, x):
        return self.model(x)

    def unfreeze(self):
        """Unfreeze all layers (call after initial warm-up epochs)."""
        for param in self.model.parameters():
            param.requires_grad = True


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_model(name: str, num_classes: int = 1, pretrained: bool = True,
              **kwargs) -> nn.Module:
    """
    Model factory.

    Args:
        name: One of 'custom_cnn', 'resnet18', 'resnet34', 'resnet50'.
        num_classes: 1 for binary (BCEWithLogitsLoss), >1 for multi-class.
        pretrained: Use ImageNet pretrained weights (ResNet only).
        **kwargs: Extra kwargs forwarded to the model constructor.

    Returns:
        nn.Module instance.
    """
    name = name.lower()
    if name == "custom_cnn":
        kwargs.pop("freeze_backbone", None)  # ResNet-only arg
        return CustomCNN(num_classes=num_classes, **kwargs)
    if name in {"resnet18", "resnet34", "resnet50"}:
        return ResNetClassifier(backbone=name, num_classes=num_classes,
                                 pretrained=pretrained, **kwargs)
    raise ValueError(f"Unknown model name: '{name}'. "
                     f"Choose from: custom_cnn, resnet18, resnet34, resnet50.")


if __name__ == "__main__":
    # Quick smoke test
    x = torch.randn(2, 3, 224, 224)

    cnn = get_model("custom_cnn", num_classes=1)
    print("CustomCNN output:", cnn(x).shape)        # (2, 1)

    res = get_model("resnet18", num_classes=1)
    print("ResNet18 output:", res(x).shape)         # (2, 1)

    res10 = get_model("resnet18", num_classes=10)
    print("ResNet18 CIFAR-10 output:", res10(x).shape)  # (2, 10)
