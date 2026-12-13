# -*- coding: utf-8 -*-
"""评估脚本：在测试集上计算 Top-1/Top-5、按类准确率、混淆矩阵、错误样例。

用法：
    python src/evaluate.py --ckpt results/best_full.pth --out results
"""
import argparse
import json
import os
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torchvision.datasets import Food101

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ROOT, IndexedFood101, build_loader, dataset_labels, val_transform
from model import build_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, default=r"D:\Code\dl-food-classification\results")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-batches", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    classes = ckpt["classes"]
    model = build_model(len(classes)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"[加载] {args.ckpt}  epoch={ckpt.get('epoch')}  val_top1={ckpt.get('val_top1'):.4f}")

    probe = Food101(root=ROOT, split="test", download=False)
    test_ds = IndexedFood101(ROOT, "test", list(range(len(dataset_labels(probe)))), val_transform())
    loader = build_loader(test_ds, args.batch_size, False, args.workers)
    print(f"[测试集] {len(test_ds)} 张")

    n = len(classes)
    conf = np.zeros((n, n), dtype=np.int64)
    correct1 = correct5 = total = 0
    samples = []  # (path, true, pred)

    with torch.no_grad():
        for bi, (x, y) in enumerate(loader):
            if args.max_batches and bi >= args.max_batches:
                break
            x, y = x.to(device), y.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(x)
            pred = logits.argmax(1)
            total += y.size(0)
            correct1 += (pred == y).sum().item()
            top5 = logits.topk(min(5, n), dim=1).indices
            correct5 += (top5 == y.view(-1, 1)).any(1).sum().item()

            for t, p in zip(y.cpu().tolist(), pred.cpu().tolist()):
                conf[t, p] += 1
            if len(samples) < 4000:
                idxs = torch.nonzero(pred != y, as_tuple=False).flatten().tolist()
                for k in idxs[:20]:
                    gi = bi * args.batch_size + k
                    if gi < len(test_ds):
                        samples.append((test_ds.indices[gi], int(y[k]), int(pred[k])))

    top1 = correct1 / total
    top5 = correct5 / total
    per_class = conf.diagonal() / np.maximum(conf.sum(1), 1)

    print(f"[结果] top1={top1*100:.2f}%  top5={top5*100:.2f}%  n={total}")
    print(f"[按类] 最好 {classes[int(per_class.argmax())]} {per_class.max()*100:.1f}%  "
          f"最差 {classes[int(per_class.argmin())]} {per_class.min()*100:.1f}%")

    # 保存数字
    result = {
        "ckpt": args.ckpt,
        "epoch": ckpt.get("epoch"),
        "top1": round(top1, 4),
        "top5": round(top5, 4),
        "n_test": total,
        "per_class_acc": {classes[i]: round(float(per_class[i]), 4) for i in range(n)},
    }
    with open(os.path.join(args.out, "eval_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(args.out, "confusion_matrix.npy"), conf)

    # 最易混的类别对
    off = conf.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for _ in range(10):
        ij = np.unravel_index(off.argmax(), off.shape)
        i, j = int(ij[0]), int(ij[1])
        pairs.append((classes[i], classes[j], int(off[i, j])))
        off[i, j] = 0
    print("[易混对]")
    for a, b, c in pairs:
        print(f"  {a} -> {b}: {c} 次")

    # 混淆矩阵可视化（只画每类归一化后的整体热图 + 前 40 类的子图）
    fig, ax = plt.subplots(figsize=(10, 8))
    norm = conf / np.maximum(conf.sum(1, keepdims=True), 1)
    im = ax.imshow(norm, interpolation="nearest", cmap="viridis")
    ax.set_title(f"Confusion matrix (row-normalized)  top1={top1*100:.2f}%")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    p1 = os.path.join(args.out, "confusion_matrix.png")
    fig.savefig(p1, dpi=110)
    print("混淆矩阵图:", p1)

    # 错误样例
    if samples:
        random.seed(0)
        pick = random.sample(samples, min(16, len(samples)))
        fig2, axes = plt.subplots(4, 4, figsize=(12, 12))
        for ax2, (gi, t, p) in zip(axes.ravel(), pick):
            img, _ = probe[gi]
            ax2.imshow(img)
            ax2.set_title(f"true: {classes[t]}\npred: {classes[p]}", fontsize=8)
            ax2.axis("off")
        fig2.suptitle("Misclassified examples", fontsize=14)
        fig2.tight_layout()
        p2 = os.path.join(args.out, "errors.png")
        fig2.savefig(p2, dpi=110)
        print("错误样例图:", p2)

    print("[完成]")


if __name__ == "__main__":
    main()
