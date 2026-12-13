# -*- coding: utf-8 -*-
"""从训练 CSV 画曲线：loss / top1 / top5。"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = r"D:\Code\dl-food-classification\results"


def load(csv_path):
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def plot(csv_path, out_path, title):
    rows = load(csv_path)
    ep = [int(r["epoch"]) for r in rows]
    tr = [float(r["train_loss"]) for r in rows]
    va = [float(r["val_loss"]) for r in rows]
    t1 = [float(r["val_top1"]) * 100 for r in rows]
    t5 = [float(r["val_top5"]) * 100 for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    axes[0].plot(ep, tr, marker="o", label="train loss")
    axes[0].plot(ep, va, marker="s", label="val loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(ep, t1, marker="o", label="val top-1")
    axes[1].plot(ep, t5, marker="s", label="val top-5")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("accuracy (%)")
    axes[1].set_title("Validation accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    print("曲线图:", out_path)
    print(f"最佳 val top1: {max(t1):.2f}% @ epoch {ep[t1.index(max(t1))]}")


if __name__ == "__main__":
    plot(os.path.join(ROOT, "train_baseline10.csv"),
         os.path.join(ROOT, "curve_baseline10.png"),
         "Baseline: ResNet18 + random crop/flip/jitter (10 epochs)")
