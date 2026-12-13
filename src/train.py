# -*- coding: utf-8 -*-
"""训练脚本：ResNet18 全参微调 Food-101。

用法：
    python src/train.py --per-class 100 --epochs 2 --batch-size 64      # 子集跑通
    python src/train.py --epochs 10 --batch-size 64                     # 全量训练
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_datasets, build_loader
from model import build_model

RESULTS = r"D:\Code\dl-food-classification\results"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=0, help="每类取多少张；0=全量")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--no-amp", action="store_true", help="关闭 bf16 混合精度")
    p.add_argument("--aug", type=str, default="basic", choices=["none", "basic", "strong"],
                   help="数据增强强度")
    p.add_argument("--mixup", type=float, default=0.0, help="Mixup 的 alpha（0 表示关闭）")
    p.add_argument("--cutmix", type=float, default=0.0, help="CutMix 的 alpha（0 表示关闭）")
    p.add_argument("--tag", type=str, default="", help="结果文件名后缀")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit-batches", type=int, default=0, help="只跑前 N 个 batch（调试用）")
    return p.parse_args()


def evaluate(model, loader, device, topk=(1, 5), max_batches=0):
    model.eval()
    correct = {k: 0 for k in topk}
    total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")

    with torch.no_grad():
        for bi, (x, y) in enumerate(loader):
            if max_batches and bi >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(x)
            loss_sum += crit(logits.float(), y).item()
            total += y.size(0)
            for k in topk:
                kk = min(k, logits.size(1))
                top = logits.topk(kk, dim=1).indices
                correct[k] += (top == y.view(-1, 1)).any(dim=1).sum().item()

    model.train()
    acc = {k: correct[k] / max(1, total) for k in topk}
    return acc, loss_sum / max(1, total), total


def apply_mix(x, y, mixup_a: float, cutmix_a: float, rng: random.Random):
    """随机选择 Mixup 或 CutMix，返回 (混合后的x, y_a, y_b, lam)。

    未启用时返回 (x, y, None, None)。
    """
    if mixup_a <= 0 and cutmix_a <= 0:
        return x, y, None, None

    use_mixup = mixup_a > 0 and (cutmix_a <= 0 or rng.random() < 0.5)
    perm = torch.randperm(x.size(0), device=x.device)

    if use_mixup:
        lam = rng.betavariate(mixup_a, mixup_a)
        x = lam * x + (1.0 - lam) * x[perm]
        return x, y, y[perm], lam

    lam = rng.betavariate(cutmix_a, cutmix_a)
    h, w = x.shape[2], x.shape[3]
    rh, rw = int(h * math.sqrt(1.0 - lam)), int(w * math.sqrt(1.0 - lam))
    cy, cx = rng.randrange(h), rng.randrange(w)
    y1, y2 = max(cy - rh // 2, 0), min(cy + rh // 2, h)
    x1, x2 = max(cx - rw // 2, 0), min(cx + rw // 2, w)
    x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1) / (h * w))
    return x, y, y[perm], lam


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(RESULTS, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    tag = args.tag or (f"subset{args.per_class}" if args.per_class else "full")
    ckpt_path = os.path.join(RESULTS, f"best_{tag}.pth")
    log_path = os.path.join(RESULTS, f"train_{tag}.csv")

    print(f"[数据] per_class={args.per_class or '全部'} size={args.size} aug={args.aug}")
    train_ds, val_ds, test_ds, classes = build_datasets(
        per_class=args.per_class, size=args.size, aug=args.aug)
    train_loader = build_loader(train_ds, args.batch_size, True, args.workers)
    val_loader = build_loader(val_ds, args.batch_size, False, args.workers)
    print(f"[数据] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} classes={len(classes)}", flush=True)
    print(f"[数据] steps/epoch={len(train_loader)}", flush=True)

    model = build_model(len(classes)).to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(len(train_loader) * args.warmup_epochs)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = LambdaLR(opt, lr_lambda)

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_top1", "val_top5",
                         "lr", "epoch_sec", "best_top1"])

    best_top1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, seen = 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", ncols=100)
        for bi, (x, y) in enumerate(pbar):
            if args.limit_batches and bi >= args.limit_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x_in, y_a, y_b, lam = apply_mix(x, y, args.mixup, args.cutmix, rng)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=(not args.no_amp) and torch.cuda.is_available()):
                logits = model(x_in)
                if lam is None:
                    loss = crit(logits.float(), y_a)
                else:
                    loss = lam * crit(logits.float(), y_a) + (1 - lam) * crit(logits.float(), y_b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            loss_sum += loss.item() * y.size(0)
            seen += y.size(0)
            pbar.set_postfix(loss=f"{loss_sum/seen:.4f}", lr=f"{sched.get_last_lr()[0]:.2e}")

        train_loss = loss_sum / max(1, seen)
        acc, val_loss, n_val = evaluate(model, val_loader, device)
        dt = time.time() - t0

        if acc[1] > best_top1:
            best_top1 = acc[1]
            torch.save({"model": model.state_dict(), "classes": classes, "epoch": epoch,
                        "val_top1": acc[1], "args": vars(args)}, ckpt_path)
            flag = " *best*"
        else:
            flag = ""

        print(f"[epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
              f"top1={acc[1]*100:.2f}% top5={acc[5]*100:.2f}% "
              f"lr={sched.get_last_lr()[0]:.2e} {dt:.1f}s{flag}", flush=True)

        with open(log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}",
                             f"{acc[1]:.4f}", f"{acc[5]:.4f}",
                             f"{sched.get_last_lr()[0]:.2e}", f"{dt:.1f}", f"{best_top1:.4f}"])

    print(f"[完成] best val top1={best_top1*100:.2f}%  权重={ckpt_path}", flush=True)
    print(f"[日志] {log_path}", flush=True)


if __name__ == "__main__":
    main()
