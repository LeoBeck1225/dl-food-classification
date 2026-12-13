# -*- coding: utf-8 -*-
"""模型：ResNet18（ImageNet 预训练）→ 101 类。"""
from torch import nn
from torchvision import models


def build_model(num_classes: int = 101, pretrained: bool = True, dropout: float = 0.0):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if dropout > 0:
        model.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(model.fc.in_features, num_classes),
        )
    else:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


if __name__ == "__main__":
    import torch
    m = build_model()
    n_param = sum(p.numel() for p in m.parameters())
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"ResNet18: {n_param/1e6:.1f}M params, trainable {n_train/1e6:.1f}M")
    print("output:", m(torch.zeros(2, 3, 224, 224)).shape)
