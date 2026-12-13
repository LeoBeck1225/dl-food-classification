# -*- coding: utf-8 -*-
"""数据管线：Food-101 的 Dataset / 变换 / DataLoader / 子集与划分。

设计要点：
- 训练变换：RandomResizedCrop(224) + 水平翻转 + 轻量颜色抖动（避免拉伸变形）
- 验证变换：Resize(256) + CenterCrop(224)
- 类别均衡，按类抽样做子集；训练/验证按 9:1 分层划分
"""
import random
from collections import defaultdict
from typing import List, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import Food101

ROOT = r"D:\Code\dl-food-classification\data"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def train_transform(size: int = 224, aug: str = "basic"):
    """aug 三档：
    - none   : 只做 resize+中心裁剪（用于调试）
    - basic  : RandomResizedCrop + 水平翻转 + 轻颜色抖动
    - strong : basic + RandAugment(2,9) + RandomErasing(p=0.25)
    """
    if aug == "none":
        return val_transform(size)

    ops = [transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
           transforms.RandomHorizontalFlip()]
    if aug == "strong":
        ops.append(transforms.RandAugment(num_ops=2, magnitude=9))
    ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2))
    ops += [transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if aug == "strong":
        ops.append(transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)))
    return transforms.Compose(ops)


def val_transform(size: int = 224):
    resize = int(round(size * 256 / 224))
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class IndexedFood101(Dataset):
    """按给定索引取图，并施加指定变换。"""

    def __init__(self, root: str, split: str, indices: List[int], transform):
        self.base = Food101(root=root, split=split, download=False)
        self.indices = list(indices)
        self.transform = transform
        self.classes = self.base.classes

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        img, label = self.base[self.indices[i]]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def dataset_labels(ds) -> List[int]:
    """兼容 torchvision 新旧版本：返回每张图对应的标签。"""
    if hasattr(ds, "_labels") and ds._labels is not None:
        return list(ds._labels)
    if hasattr(ds, "samples"):
        return [y for _, y in ds.samples]
    if hasattr(ds, "targets"):
        return list(ds.targets)
    raise AttributeError(f"无法从 {type(ds).__name__} 取标签")


def _class_indices(labels: List[int]) -> dict:
    out = defaultdict(list)
    for i, y in enumerate(labels):
        out[y].append(i)
    return out


def stratified_split(indices: List[int], labels: List[int], val_ratio: float, seed: int):
    """按类别分层划分，保证验证集类别分布与训练集一致。"""
    by_class = defaultdict(list)
    for i in indices:
        by_class[labels[i]].append(i)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for y, idxs in by_class.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio)))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


def build_datasets(
    root: str = ROOT,
    per_class: int = 0,
    val_ratio: float = 0.1,
    seed: int = 0,
    size: int = 224,
    aug: str = "basic",
):
    """返回 (train_ds, val_ds, test_ds, class_names)。

    per_class > 0 时只取每类前 per_class 张（用于快速跑通）；
    per_class = 0 表示使用全部 75,750 张训练图。
    """
    probe = Food101(root=root, split="train", download=False)
    labels = dataset_labels(probe)
    n_classes = len(probe.classes)

    if per_class > 0:
        by_class = _class_indices(labels)
        rng = random.Random(seed)
        pool = []
        for y in range(n_classes):
            idxs = by_class[y][:]
            rng.shuffle(idxs)
            pool.extend(idxs[:per_class])
        pool.sort()
    else:
        pool = list(range(len(labels)))

    train_idx, val_idx = stratified_split(pool, labels, val_ratio, seed)

    train_ds = IndexedFood101(root, "train", train_idx, train_transform(size, aug))
    val_ds = IndexedFood101(root, "train", val_idx, val_transform(size))

    test_probe = Food101(root=root, split="test", download=False)
    test_ds = IndexedFood101(root, "test", list(range(len(dataset_labels(test_probe)))), val_transform(size))
    return train_ds, val_ds, test_ds, probe.classes


def build_loader(ds, batch_size: int, shuffle: bool, workers: int = 8):
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
        drop_last=shuffle,
    )


if __name__ == "__main__":
    tr, va, te, classes = build_datasets(per_class=3)
    print(f"train={len(tr)} val={len(va)} test={len(te)} classes={len(classes)}")
    loader = build_loader(tr, batch_size=4, shuffle=True, workers=0)
    x, y = next(iter(loader))
    print("batch:", tuple(x.shape), x.dtype, "labels:", y.tolist())
