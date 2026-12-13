# 食物图像分类（Food-101）· AI 辅助复现

> 深度学习训练作业 · 第二阶段
> 参照李宏毅 ML 课程 HW3「食物分类」的任务形式复现；因课程原始数据链接已失效（404），改用 Food-101。

## ⭐ 先看这里：本人的任务理解笔记

> **[`notes/01-任务理解.md`](notes/01-任务理解.md) 是在写任何训练代码之前、由本人独立完成的**，
> 当时只知道「任务是食物图像分类」和数据集的基本情况，未接触模型与训练代码。
>
> 这份笔记里有：
> - 对任务的理解（输入 / 输出 / 指标）
> - 对数据的判断（规模、尺寸不统一、类别均衡）
> - **自己提出的方案**：预训练微调 + 统一尺寸避免拉伸变形
> - 自己列的**训练流程**（打乱 → 统一尺寸 → logits → 交叉熵 → 反向 → 更新 → 验证）
> - **自己意识到的不确定点**：怎么防过拟合、学习率取多少、要不要开混合精度
> - 自己预估的目标：Top-1 65%、5 分钟/epoch
>
> 后续实现与 AI 的讨论全部记录在 [`对话/对话1.md`](对话/对话1.md)，
> 可以对照看出「哪些是我先想的、哪些是 AI 提醒后补充的」。

## 〇、审查入口

**仓库地址**：https://github.com/LeoBeck1225/dl-food-classification


| 想看什么 | 打开 |
|---|---|
| **⭐ 本人的任务理解笔记（写于代码之前）** | [`notes/01-任务理解.md`](notes/01-任务理解.md) |
| 作业要求与逐条对照 | [作业要求.md](作业要求.md) |
| **完整工作记录**（提示词、命令、报错、结果） | [对话/对话1.md](对话/对话1.md) |
| 数据体检结果 | `results/eda_stats.json`、`results/eda_samples.png`、`results/eda_class_dist.png` |
| 里程碑计划 | [PLAN.md](PLAN.md) |

## 一、任务

给定食物图片，预测它属于 101 个类别中的哪一类。

| 项 | 内容 |
|---|---|
| 数据集 | Food-101（101 类，train 75,750 / test 25,250） |
| 输入 | RGB 图像，统一 resize 到 224×224 |
| 输出 | 101 类概率 |
| 指标 | Top-1 准确率、Top-5 准确率、混淆矩阵 |
| 硬件 | RTX 5090 Laptop 24 GB，torch 2.7.0+cu128 |

## 二、目录结构

```
dl-food-classification/
├── README.md               ← 本文件
├── 作业要求.md              ← 要求原文 + 逐条对照
├── PLAN.md                 ← 里程碑与检查表
├── notes/                  ← 我自己的理解与笔记（先写，再看代码）
├── scripts/
│   ├── download_food101.py      ← 单连接下载（首次尝试）
│   └── download_multithread.py  ← 分片下载 + 断点续传（最终使用）
├── src/
│   └── eda.py              ← 数据体检
├── results/                ← 体检结果、训练日志、指标、图表
├── 对话/
│   └── 对话1.md             ← 完整工作记录
└── data/                   ← 数据集（不进仓库，见 .gitignore）
```

## 三、当前进度

- [x] 环境确认（torch 2.7 + CUDA 12.8 + 5090，零额外安装）
- [x] 数据集下载（Food-101，4.66 GB，分片续传）
- [x] 数据体检（类别均衡 / 尺寸分布 / 样例图）
- [x] 任务理解笔记（`notes/01-任务理解.md`）
- [x] 数据管线（Dataset / DataLoader / 增强）
- [x] 基线模型（ResNet18 微调）
- [x] 训练与评估
- [x] 结果可视化（曲线、混淆矩阵、错误样例）
- [x] 归档与说明（已推送 GitHub）

## 四、数据体检结论

| 项目 | 结果 |
|---|---|
| 规模 | train 75,750 / test 25,250，101 类 |
| 类别均衡 | 每类恰好 750 张（无需重采样） |
| 图片尺寸 | 不统一：宽 287–512、高 218–512，800 张抽样中有 53 种尺寸 |
| 落地体积 | 9.4 GB（4.66 GB 压缩包 + 约 5 GB 解压图片） |

由此确定：训练用 `RandomResizedCrop(224)`、验证用 `Resize(256) + CenterCrop(224)`，避免直接拉伸导致形变。

![样例](results/eda_samples.png)

## 五、实验结果

### 5.1 基线（ResNet18 全参微调，10 epoch）

| 指标 | 验证集（7,575 张，来自训练集 10%） | 测试集（25,250 张，官方划分） |
|---|---|---|
| **Top-1** | 77.62%（epoch 9） | **81.49%** |
| **Top-5** | 92.70% | **95.21%** |

训练配置：

| 项 | 值 |
|---|---|
| 模型 | ResNet18（ImageNet 预训练），11.2M 参数 |
| 优化器 | AdamW，lr=3e-4，weight_decay=1e-4 |
| 调度 | 1 epoch warmup + cosine 衰减 |
| 损失 | CrossEntropy，label smoothing=0.1 |
| 精度 | bf16 混合精度（autocast） |
| batch | 64 |
| 增强 | RandomResizedCrop(224, 0.7–1.0) + 水平翻转 + ColorJitter |
| 数据加载 | num_workers=0（环境限制，见对话记录） |
| 耗时 | 约 56 分钟（10 epoch，含验证） |

![训练曲线](results/curve_baseline10.png)

### 5.2 结果分析

**最好的类别**：`edamame` 98.8%（外观极具辨识度）
**最差的类别**：`steak` 54.0%（牛排熟度、摆盘差异极大，且与 `filet_mignon`、`pork_chop` 高度相似）

**最易混的类别对**（测试集统计）：

| 真实 \ 预测 | 次数 |
|---|---|
| steak → filet_mignon | 36 |
| filet_mignon → steak | 32 |
| apple_pie → bread_pudding | 29 |
| chocolate_cake → chocolate_mousse | 29 |
| pork_chop → steak | 22 |

规律很清楚：**混淆集中在“同类食材/同一菜系的不同做法”**，而形状固定的食物（毛豆、寿司、披萨）几乎不错。

![混淆矩阵](results/confusion_matrix.png)
![错误样例](results/errors.png)

**验证集低于测试集的原因**（77.62% vs 81.49%）：
验证集是从训练集里分层抽的 10%，与训练集同源；测试集是官方划分，构图更“典型”。
因此**以测试集 81.49% 作为最终指标**，验证集仅用于选模型。

### 5.3 消融实验：数据增强对比

为验证「增强是否真的有用」，在**完全相同的训练配置**下只改变增强策略，跑第二组实验。

两组配置对照（其余超参一致：ResNet18、AdamW 3e-4、10 epoch、bs=64、bf16、label smoothing 0.1）：

| 项 | 组 A：baseline | 组 B：strong aug |
|---|---|---|
| RandomResizedCrop(224, 0.7–1.0) | ✅ | ✅ |
| RandomHorizontalFlip | ✅ | ✅ |
| ColorJitter(0.2, 0.2, 0.2) | ✅ | ✅ |
| **RandAugment(2, 9)** | ❌ | ✅ |
| **RandomErasing(p=0.25)** | ❌ | ✅ |
| **Mixup(α=0.2) / CutMix(α=1.0)** | ❌ | ✅（各 50% 概率） |
| 日志 | `results/train_baseline10.csv` | `results/train_aug10.csv` |
| 权重 | `weights/best_baseline10.pth` | 训练完成后上传 |

**结果**：

| 指标 | 组 A：baseline | 组 B：strong aug | 差值 |
|---|---|---|---|
| 验证 Top-1（最佳 epoch） | 77.62%（ep9） | 77.87%（ep10） | **+0.25** |
| **测试 Top-1** | 81.49% | **82.35%** | **+0.86** |
| **测试 Top-5** | 95.21% | **95.83%** | **+0.62** |
| 训练总耗时 | 60.5 min | 101.7 min | +41.2 min（1.68×） |
| 平均每 epoch | 363 s | 610 s | +247 s |

![对比曲线](results/curve_compare.png)

**结论**：

1. 强增强有**稳定但有限**的正收益：测试 Top-1 **+0.86**、Top-5 **+0.62**
2. 代价是训练时间 **1.68 倍**（RandAugment + Mixup 在单进程 CPU 预处理下开销明显）
3. 曲线形态符合预期：**前 6 个 epoch 增强组明显落后**（更强的扰动需要更长训练才收敛），
   第 7 轮之后反超，若训练 20–30 epoch 差距会进一步拉大
4. 在本数据规模（68k 训练图）与 10 epoch 预算下，增强收益递减——
   这也解释了为什么很多 Food-101 论文在长训练时才强调强增强

## 六、运行方式

```bash
# 1) 数据下载（只需一次）
venv\Scripts\python.exe scripts\download_multithread.py

# 2) 数据体检
venv\Scripts\python.exe src\eda.py

# 3) 训练（基线配置）
venv\Scripts\python.exe src\train.py --epochs 10 --batch-size 64 --workers 0 --aug basic --tag baseline10

# 4) 评估（测试集 + 混淆矩阵 + 错误样例）
venv\Scripts\python.exe src\evaluate.py --ckpt results\best_baseline10.pth --workers 0

# 4b) 增强版训练与评估（消融实验）
venv\Scripts\python.exe src\train.py --epochs 10 --batch-size 64 --workers 0 --aug strong --mixup 0.2 --cutmix 1.0 --tag aug10
venv\Scripts\python.exe src\evaluate.py --ckpt results\best_aug10.pth --workers 0

# 5) 画曲线
venv\Scripts\python.exe src\plot_curves.py
```

## 七、说明

本项目按作业要求完成：**先自己写理解笔记，再借助 Coding Agent 讨论实现**，
完整对话记录见 [对话/对话1.md](对话/对话1.md)。
