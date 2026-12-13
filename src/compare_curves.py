# -*- coding: utf-8 -*-
"""生成 baseline vs strong-aug 的对比曲线与对比表。"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\Code\dl-food-classification\results"


def load(name):
    rows = []
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def series(rows, key, scale=1.0):
    return [float(r[key]) * scale for r in rows]


base = load("train_baseline10.csv")
aug = load("train_aug10.csv")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))

axes[0].plot(series(base, "epoch"), series(base, "train_loss"), "o-", label="baseline train")
axes[0].plot(series(base, "epoch"), series(base, "val_loss"), "s--", label="baseline val")
axes[0].plot(series(aug, "epoch"), series(aug, "train_loss"), "o-", label="strong-aug train")
axes[0].plot(series(aug, "epoch"), series(aug, "val_loss"), "s--", label="strong-aug val")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")
axes[0].set_title("Loss: baseline vs strong aug")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

axes[1].plot(series(base, "epoch"), series(base, "val_top1", 100), "o-", label="baseline top-1")
axes[1].plot(series(base, "epoch"), series(base, "val_top5", 100), "s--", label="baseline top-5")
axes[1].plot(series(aug, "epoch"), series(aug, "val_top1", 100), "o-", label="strong-aug top-1")
axes[1].plot(series(aug, "epoch"), series(aug, "val_top5", 100), "s--", label="strong-aug top-5")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("accuracy (%)")
axes[1].set_title("Validation accuracy")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("Ablation: data augmentation (ResNet18, 10 epochs)")
fig.tight_layout()
out = os.path.join(ROOT, "curve_compare.png")
fig.savefig(out, dpi=120)
print("对比图:", out)

for name, rows in (("baseline", base), ("strong-aug", aug)):
    secs = sum(float(r["epoch_sec"]) for r in rows)
    best = max(float(r["val_top1"]) for r in rows)
    print(f"{name:11s} 总训练 {secs/60:.1f} min | 最佳 val top1 {best*100:.2f}% | "
          f"平均 {secs/len(rows):.0f} s/epoch")
