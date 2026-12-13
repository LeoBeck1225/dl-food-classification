# 模型权重

本目录存放训练得到的模型权重，便于复现评估结果。

## 当前文件

| 文件 | 模型 | 训练配置 | 验证 Top-1 | **测试 Top-1** | 测试 Top-5 |
|---|---|---|---|---|---|
| `best_baseline10.pth` | ResNet18 | 10 epoch / basic aug | 77.62% | 81.49% | 95.21% |
| **`best_aug10.pth`** | ResNet18 | 10 epoch / **strong aug + Mixup/CutMix** | 77.87% | **82.35%** | **95.83%** |

对比实验细节见根目录 `README.md` 第 5.3 节。

## 文件信息

```
文件名   : best_baseline10.pth
大小     : 42.9 MB (44,996,107 字节)
SHA256   : 8dcebef67fa87108bb01e639b18db8ca61fbdd1653d2cf044e24c90b7fca3c16
MD5      : e4d10a637af7ab974d874fa7e326b486
最佳 epoch: 9
参数量   : 11.24 M

文件名   : best_aug10.pth
大小     : 42.9 MB (44,995,467 字节)
SHA256   : b289f7440569dbaf7440f15cfdf70f756bb4dc61bb9ed1f9d7166531e8c5d7c7
最佳 epoch: 10
参数量   : 11.24 M
```

## 如何加载

```python
import torch
from src.model import build_model

ckpt = torch.load("weights/best_baseline10.pth", map_location="cpu", weights_only=False)
model = build_model(len(ckpt["classes"]))
model.load_state_dict(ckpt["model"])
model.eval()

print(ckpt["epoch"], ckpt["val_top1"], ckpt["args"])
```

权重字典包含五个键：

| 键 | 内容 |
|---|---|
| `model` | state_dict（ResNet18 → 101 类） |
| `classes` | 101 个类名（顺序即输出索引） |
| `epoch` | 最佳验证 Top-1 所在的 epoch |
| `val_top1` | 该 epoch 的验证集 Top-1 |
| `args` | 训练超参数（便于复现） |

## 如何重新生成

```bash
# 训练（约 56 分钟，RTX 5090）
venv\Scripts\python.exe src\train.py --epochs 10 --batch-size 64 --workers 0 --aug basic --tag baseline10

# 评估（测试集 Top-1/Top-5 + 混淆矩阵 + 错误样例）
venv\Scripts\python.exe src\evaluate.py --ckpt results\best_baseline10.pth --workers 0
```

权重文件较大（43 MB），使用 Git LFS 存储；若未安装 LFS，可用上面的命令重新训练获得等价权重。
