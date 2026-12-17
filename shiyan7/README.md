# 实验 7 ResNet 残差网络与迁移学习实验报告

## 一、实验目的

1. 理解 ResNet‑18 残差网络的网络结构，掌握 BasicBlock 残差块、跳跃连接的工作原理，理解残差连接解决深度网络退化的机制。
2. 掌握 PyTorch 加载官方预训练 ResNet 模型的方法，学会修改模型最后全连接层适配新的分类任务。
3. 理解迁移学习原理，对比**加载预训练权重微调**与**从零随机初始化训练**两种模式在小数据集上的性能差异。
4. 掌握数据集预处理、数据增强、学习率调度、L2 正则、早停等模型收敛优化手段。
5. 能够使用损失‑准确率曲线、混淆矩阵完成模型结果可视化与模型性能评估。

## 二、实验内容与实验步骤

1. **导入依赖库**：导入 pytorch 核心模块、数据集、可视化、模型评估相关库。

```python
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Subset, DataLoader
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
from torchsummary import summary
from sklearn.metrics import confusion_matrix
import seaborn as sns
```

2. **超参数与设备配置**：设置 batch_size、最大训练轮数 epochs，自动选择 GPU/CPU。配置数据集采样比例，设置正则、早停超参。
```python
batch_size = 16
epochs = 15          # 增加训练轮次保证收敛
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs("res", exist_ok=True)

# 数据集采样比例：n=3 使用1/3的数据，比原来1/5样本更多，有利于收敛
n = 3
rng = np.random.default_rng(42)
```

3. **数据预处理与加载**
   - 区分训练集、测试集 transform；训练集增加随机水平翻转做数据增强；测试集仅做 resize 与通道转换。
   - 使用`Subset`抽取部分数据集减小训练开销；构建 DataLoader。

```python
# 训练集使用数据增强，测试集不增强
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.4),    # 随机水平翻转增强
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

train_full = datasets.FashionMNIST(root='data', train=True, download=True, transform=train_transform)
test_full = datasets.FashionMNIST(root='data', train=False, download=True, transform=test_transform)

# 采样子集
train_idx = rng.choice(len(train_full), len(train_full) // n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full) // n, replace=False)
train_dataset = Subset(train_full, train_idx)
test_dataset = Subset(test_full, test_idx)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
```

4. **构建 ResNet‑18 模型**
   - 两种模式：加载官方预训练权重 / 随机初始化权重。
   - 修改模型 fc 层输出为 10，适配 Fashion‑MNIST 十分类任务。使用`torchsummary`打印网络结构。
```python

```

5. **定义训练函数**
   - 训练阶段：开启`model.train()`；梯度清零、前向传播、交叉熵损失计算、反向传播、参数更新。
   - 测试阶段：开启`model.eval()`与`torch.no_grad()`关闭梯度，计算测试集损失、准确率，保存全部预测标签与真实标签。
   - 集成 Adam 优化器、L2 权重衰减、ReduceLROnPlateau 学习率衰减、早停机制，保存最优模型权重。
```python
def train_model(use_pretrained: bool, lr: float, weight_decay=1e-4, patience=4):
    """
    :param use_pretrained: 是否加载预训练权重
    :param lr: 初始学习率
    :param weight_decay:L2正则权重衰减，抑制过拟合震荡
    :param patience:早停：测试loss连续patience轮不下降，提前终止训练
    """
    if use_pretrained:
        print("\n======== 使用预训练权重【迁移学习微调】 ========")
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    else:
        print("\n======== 从零训练，不使用预训练权重 ========")
        model = models.resnet18(weights=None)

    # 修改输出层为10分类
    model.fc = nn.Linear(model.fc.in_features, 10)
    model = model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    # 学习率调度器：测试损失不再下降时自动衰减学习率，factor=0.5，最小学习率下限1e‑7
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2, min_lr=1e-7
    )

    print("\n模型结构摘要：")
    summary(model, input_size=(3, 224, 224))

    accs = []
    losses = []
    best_loss = float('inf')
    early_stop_count = 0
    best_model_state = None

    for epoch in range(epochs):
        # ----------------训练阶段----------------
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = F.cross_entropy(out, y)
            loss.backward()
            optimizer.step()

        # ----------------测试阶段----------------
        model.eval()
        correct = 0
        total_loss = 0.0
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                batch_loss = F.cross_entropy(out, y).item()
                total_loss += batch_loss
                preds = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        avg_loss = total_loss / len(test_loader)
        acc = correct / len(test_dataset)
        accs.append(acc)
        losses.append(avg_loss)

        print(f"Epoch [{epoch+1}/{epochs}] Loss:{avg_loss:.4f} Acc:{acc:.4f} LR:{optimizer.param_groups[0]['lr']:.2e}")

        # 更新学习率调度器，传入测试损失
        lr_scheduler.step(avg_loss)

        # 保存最优模型 & 早停逻辑
        if avg_loss < best_loss:
            best_loss = avg_loss
            best_model_state = model.state_dict()
            early_stop_count = 0
        else:
            early_stop_count +=1
            if early_stop_count >= patience:
                print(f"测试损失连续{patience}轮未下降，触发早停，结束训练")
                break

    # 加载最优参数返回
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return accs, losses, model, all_labels, all_preds
```

6. **模型训练**：分别完成**预训练权重微调**、**无预训练从零训练**两组实验。


7. **结果可视化**
   1. 绘制预训练模型测试损失、测试准确率曲线；
   2. 绘制混淆矩阵热力图，分析各类别分类效果；
   3. 绘制有无预训练权重的 loss‑acc 对比曲线。
  

8. **结果分析**：对比两组模型收敛速度、最终精度，分析迁移学习效果、残差网络性能。
