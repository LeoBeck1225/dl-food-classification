# -*- coding: utf-8 -*-
"""Food-101 多线程分段下载（支持续传）。

- 已有 .partN 且大小正确 → 跳过
- 只补缺失/损坏的分片
- 全部就绪后合并、解压、用 torchvision 校验
"""
import os
import tarfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "https://data.vision.ee.ethz.ch/cvl/food-101.tar.gz"
ROOT = r"D:\Code\dl-food-classification\data"
TAR_PATH = os.path.join(ROOT, "food-101.tar.gz")
CHUNK = 8 * 1024 * 1024
WORKERS = 5
RETRIES = 8


def head_size():
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def part_path(idx):
    return f"{TAR_PATH}.part{idx}"


def valid(idx, size):
    p = part_path(idx)
    return os.path.exists(p) and os.path.getsize(p) == size


def download_range(idx, start, end):
    """返回 True 表示成功。"""
    size = end - start + 1
    for attempt in range(RETRIES):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=90) as r:
                data = r.read()
            if len(data) != size:
                raise IOError(f"size {len(data)} != {size}")
            tmp = part_path(idx) + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, part_path(idx))
            return True
        except Exception as e:
            wait = min(2 ** attempt, 20)
            print(f"  chunk {idx} 第 {attempt+1} 次失败({e})，{wait}s 后重试", flush=True)
            time.sleep(wait)
    return False


def main():
    os.makedirs(ROOT, exist_ok=True)
    total = head_size()
    n_chunks = (total + CHUNK - 1) // CHUNK
    print(f"总大小 {total/1024**3:.2f} GB，{n_chunks} 段", flush=True)

    ranges = []
    for idx in range(n_chunks):
        s = idx * CHUNK
        e = min(s + CHUNK - 1, total - 1)
        ranges.append((idx, s, e))

    missing = []
    done_bytes = 0
    for idx, s, e in ranges:
        size = e - s + 1
        if valid(idx, size):
            done_bytes += size
        else:
            missing.append((idx, s, e))

    print(f"已完成 {done_bytes/1024**2:.0f} MB，缺 {len(missing)} 段", flush=True)

    if missing:
        ok_count = 0
        lock = threading.Lock()

        def task(item):
            nonlocal ok_count
            idx, s, e = item
            ok = download_range(idx, s, e)
            with lock:
                if ok:
                    ok_count += 1
                    print(f"  补下 {ok_count}/{len(missing)} (chunk {idx})", flush=True)
                else:
                    print(f"  !! chunk {idx} 最终失败", flush=True)

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(task, missing))

    # 校验所有分片齐全
    bad = [idx for idx, s, e in ranges if not valid(idx, e - s + 1)]
    if bad:
        print(f"仍有 {len(bad)} 段缺失: {bad[:20]}，请重新运行本脚本续传", flush=True)
        raise SystemExit(1)

    # 合并
    print("合并分段...", flush=True)
    with open(TAR_PATH, "wb") as out:
        for idx, s, e in ranges:
            with open(part_path(idx), "rb") as f:
                while True:
                    buf = f.read(4 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
            os.remove(part_path(idx))
    print(f"合并完成: {os.path.getsize(TAR_PATH)/1024**3:.2f} GB", flush=True)

    # 解压
    target = os.path.join(ROOT, "food-101", "images")
    if os.path.isdir(target):
        print("已解压，跳过", flush=True)
    else:
        print("解压中...", flush=True)
        t0 = time.time()
        with tarfile.open(TAR_PATH, "r:gz") as tar:
            tar.extractall(ROOT)
        print(f"解压完成 {time.time()-t0:.0f}s", flush=True)

    from torchvision.datasets import Food101
    tr = Food101(root=ROOT, split="train", download=False)
    te = Food101(root=ROOT, split="test", download=False)
    print(f"OK train={len(tr)} test={len(te)} classes={len(tr.classes)}", flush=True)


if __name__ == "__main__":
    main()
