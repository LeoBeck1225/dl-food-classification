# -*- coding: utf-8 -*-
"""下载并解压 Food-101（torchvision 自带，无第三方依赖）。"""
import time

from torchvision.datasets import Food101

ROOT = r"D:\Code\dl-food-classification\data"

t0 = time.time()
print("开始下载/校验 Food-101 ...", flush=True)
train = Food101(root=ROOT, split="train", download=True)
test = Food101(root=ROOT, split="test", download=True)
print(f"train={len(train)}  test={len(test)}  耗时 {time.time()-t0:.0f}s", flush=True)
print("类别数:", len(train.classes), flush=True)
print("样例类别:", train.classes[:10], flush=True)

img, label = train[0]
print("第一张:", img.size, img.mode, "label:", train.classes[label], flush=True)
