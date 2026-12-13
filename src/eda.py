# -*- coding: utf-8 -*-
"""Food-101 数据体检：类别分布、图片尺寸分布、样例九宫格。"""
import json
import os
import random
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.datasets import Food101

ROOT = r"D:\Code\dl-food-classification\data"
OUT = r"D:\Code\dl-food-classification\results"
os.makedirs(OUT, exist_ok=True)

train = Food101(root=ROOT, split="train", download=False)
test = Food101(root=ROOT, split="test", download=False)
print(f"train={len(train)} test={len(test)} classes={len(train.classes)}")

# 1. 类别分布（train 每类应恰好 750 张）
cnt = Counter(train._labels if hasattr(train, "_labels") else [y for _, y in train.samples])
counts = [cnt[i] for i in range(len(train.classes))]
print("train 每类图片数: min=%d max=%d" % (min(counts), max(counts)))

# 2. 尺寸分布（抽样 800 张）
random.seed(0)
sizes = []
for i in random.sample(range(len(train)), 800):
    img, _ = train[i]
    sizes.append(img.size)
ws = [s[0] for s in sizes]
hs = [s[1] for s in sizes]
print("宽 min/median/max: %d / %d / %d" % (min(ws), sorted(ws)[len(ws)//2], max(ws)))
print("高 min/median/max: %d / %d / %d" % (min(hs), sorted(hs)[len(hs)//2], max(hs)))
print("尺寸完全统一的种类数: %d" % len(set(sizes)))

# 3. 样例九宫格
fig, axes = plt.subplots(4, 4, figsize=(12, 12))
for ax in axes.ravel():
    idx = random.randrange(len(train))
    img, label = train[idx]
    ax.imshow(img)
    ax.set_title(train.classes[label], fontsize=9)
    ax.axis("off")
fig.suptitle("Food-101 samples", fontsize=14)
fig.tight_layout()
p = os.path.join(OUT, "eda_samples.png")
fig.savefig(p, dpi=110)
print("样例图:", p)

# 4. 类别分布图（前 30 类）
fig2, ax2 = plt.subplots(figsize=(12, 4))
ax2.bar(range(30), counts[:30])
ax2.set_xticks(range(30))
ax2.set_xticklabels(train.classes[:30], rotation=60, ha="right", fontsize=7)
ax2.set_ylabel("images")
ax2.set_title("Train images per class (first 30)")
fig2.tight_layout()
p2 = os.path.join(OUT, "eda_class_dist.png")
fig2.savefig(p2, dpi=110)
print("分布图:", p2)

# 5. 保存统计
stats = {
    "train": len(train), "test": len(test), "classes": len(train.classes),
    "per_class_min": min(counts), "per_class_max": max(counts),
    "width_min": min(ws), "width_median": sorted(ws)[len(ws)//2], "width_max": max(ws),
    "height_min": min(hs), "height_median": sorted(hs)[len(hs)//2], "height_max": max(hs),
    "distinct_sizes_in_sample": len(set(sizes)),
}
with open(os.path.join(OUT, "eda_stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, ensure_ascii=False, indent=2)
print(json.dumps(stats, ensure_ascii=False, indent=2))
