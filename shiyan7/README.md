# 实验 7 ResNet 残差网络与迁移学习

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
```python
# 执行两组实验
accs_pretrain, losses_pretrain, model_pretrain, labels_pretrain, preds_pretrain = train_model(
    use_pretrained=True, lr=3e-4, weight_decay=1e-4
)
accs_no_pretrain, losses_no_pretrain, model_no_pretrain, _, _ = train_model(
    use_pretrained=False, lr=8e-4, weight_decay=1e-4
)
```

7. **结果可视化**
   1. 绘制预训练模型测试损失、测试准确率曲线；
   2. 绘制混淆矩阵热力图，分析各类别分类效果；
   3. 绘制有无预训练权重的 loss‑acc 对比曲线。
```python
# 绘制预训练模型loss、acc曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(losses_pretrain, marker='o')
plt.title("Test Loss Curve (Pretrained)")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(accs_pretrain, marker='o', color='orange')
plt.title("Test Accuracy Curve (Pretrained)")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.tight_layout()
plt.savefig("res/resnet18_loss_acc.png")
plt.show()

# 混淆矩阵
class_names = [str(i) for i in range(10)]
cm = confusion_matrix(labels_pretrain, preds_pretrain)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix(Pretrained)")
plt.tight_layout()
plt.savefig("res/resnet18_confusion_matrix.png")
plt.show()

# 对比曲线
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(losses_pretrain, 'o-', label='With Pretrained weights', color='red')
plt.plot(losses_no_pretrain, 's-', label='Without Pretrained weights', color='green')
plt.title("Test Loss Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(accs_pretrain, 'o-', label='With Pretrained Weights', color='red')
plt.plot(accs_no_pretrain, 's-', label='Without Pretrained Weights', color='green')
plt.title("Test Accuracy Curve Comparison", fontsize=14, fontweight='bold')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("res/resnet18_loss_acc_comparison.png")
plt.show()
```  

8. **结果分析**：对比两组模型收敛速度、最终精度，分析迁移学习效果、残差网络性能。

## 四、实验结果

### 4.1 网络结构输出

调用`summary(model, input_size=(3,224,224))`打印 ResNet‑18 网络结构：

- 网络输入尺寸：`(3,224,224)`；
- 第一层由`Conv2d + BN + ReLU + MaxPool`构成，输出特征图维度`64×56×56`；
- 网络包含 8 个 BasicBlock 残差模块，通道数变化：\(64 \to128 \to256 \to512\)；特征图尺寸不断减半\(56\times56 \to28\times28 \to14\times14 \to7\times7\)；
- 总参数量为 11181642，全部参数均可训练。跳跃连接逻辑封装在 BasicBlock 内部，打印结构不会单独显示 shortcut 通路。

### 4.2 使用预训练权重训练结果

```python
模型结构摘要：
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01
----------------------------------------------------------------
Epoch [1/15] Loss:0.2994 Acc:0.8944 LR:3.00e-04
Epoch [2/15] Loss:0.2462 Acc:0.9115 LR:3.00e-04
Epoch [3/15] Loss:0.2395 Acc:0.9127 LR:3.00e-04
Epoch [4/15] Loss:0.2277 Acc:0.9181 LR:3.00e-04
Epoch [5/15] Loss:0.2217 Acc:0.9211 LR:3.00e-04
Epoch [6/15] Loss:0.2203 Acc:0.9211 LR:3.00e-04
Epoch [7/15] Loss:0.2442 Acc:0.9187 LR:3.00e-04
Epoch [8/15] Loss:0.2437 Acc:0.9073 LR:3.00e-04
Epoch [9/15] Loss:0.2335 Acc:0.9250 LR:3.00e-04
Epoch [10/15] Loss:0.2170 Acc:0.9325 LR:1.50e-04
Epoch [11/15] Loss:0.2610 Acc:0.9256 LR:1.50e-04
Epoch [12/15] Loss:0.2568 Acc:0.9325 LR:1.50e-04
Epoch [13/15] Loss:0.2828 Acc:0.9274 LR:1.50e-04
Epoch [14/15] Loss:0.2725 Acc:0.9343 LR:7.50e-05
测试损失连续4轮未下降，触发早停，结束训练
```
### 4.3 无预训练权重从零训练结果
```python
模型结构摘要：
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1         [-1, 64, 112, 112]           9,408
       BatchNorm2d-2         [-1, 64, 112, 112]             128
              ReLU-3         [-1, 64, 112, 112]               0
         MaxPool2d-4           [-1, 64, 56, 56]               0
            Conv2d-5           [-1, 64, 56, 56]          36,864
       BatchNorm2d-6           [-1, 64, 56, 56]             128
              ReLU-7           [-1, 64, 56, 56]               0
            Conv2d-8           [-1, 64, 56, 56]          36,864
       BatchNorm2d-9           [-1, 64, 56, 56]             128
             ReLU-10           [-1, 64, 56, 56]               0
       BasicBlock-11           [-1, 64, 56, 56]               0
           Conv2d-12           [-1, 64, 56, 56]          36,864
      BatchNorm2d-13           [-1, 64, 56, 56]             128
             ReLU-14           [-1, 64, 56, 56]               0
           Conv2d-15           [-1, 64, 56, 56]          36,864
      BatchNorm2d-16           [-1, 64, 56, 56]             128
             ReLU-17           [-1, 64, 56, 56]               0
       BasicBlock-18           [-1, 64, 56, 56]               0
           Conv2d-19          [-1, 128, 28, 28]          73,728
      BatchNorm2d-20          [-1, 128, 28, 28]             256
             ReLU-21          [-1, 128, 28, 28]               0
           Conv2d-22          [-1, 128, 28, 28]         147,456
      BatchNorm2d-23          [-1, 128, 28, 28]             256
           Conv2d-24          [-1, 128, 28, 28]           8,192
      BatchNorm2d-25          [-1, 128, 28, 28]             256
             ReLU-26          [-1, 128, 28, 28]               0
       BasicBlock-27          [-1, 128, 28, 28]               0
           Conv2d-28          [-1, 128, 28, 28]         147,456
      BatchNorm2d-29          [-1, 128, 28, 28]             256
             ReLU-30          [-1, 128, 28, 28]               0
           Conv2d-31          [-1, 128, 28, 28]         147,456
      BatchNorm2d-32          [-1, 128, 28, 28]             256
             ReLU-33          [-1, 128, 28, 28]               0
       BasicBlock-34          [-1, 128, 28, 28]               0
           Conv2d-35          [-1, 256, 14, 14]         294,912
      BatchNorm2d-36          [-1, 256, 14, 14]             512
             ReLU-37          [-1, 256, 14, 14]               0
           Conv2d-38          [-1, 256, 14, 14]         589,824
      BatchNorm2d-39          [-1, 256, 14, 14]             512
           Conv2d-40          [-1, 256, 14, 14]          32,768
      BatchNorm2d-41          [-1, 256, 14, 14]             512
             ReLU-42          [-1, 256, 14, 14]               0
       BasicBlock-43          [-1, 256, 14, 14]               0
           Conv2d-44          [-1, 256, 14, 14]         589,824
      BatchNorm2d-45          [-1, 256, 14, 14]             512
             ReLU-46          [-1, 256, 14, 14]               0
           Conv2d-47          [-1, 256, 14, 14]         589,824
      BatchNorm2d-48          [-1, 256, 14, 14]             512
             ReLU-49          [-1, 256, 14, 14]               0
       BasicBlock-50          [-1, 256, 14, 14]               0
           Conv2d-51            [-1, 512, 7, 7]       1,179,648
      BatchNorm2d-52            [-1, 512, 7, 7]           1,024
             ReLU-53            [-1, 512, 7, 7]               0
           Conv2d-54            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-55            [-1, 512, 7, 7]           1,024
           Conv2d-56            [-1, 512, 7, 7]         131,072
      BatchNorm2d-57            [-1, 512, 7, 7]           1,024
             ReLU-58            [-1, 512, 7, 7]               0
       BasicBlock-59            [-1, 512, 7, 7]               0
           Conv2d-60            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-61            [-1, 512, 7, 7]           1,024
             ReLU-62            [-1, 512, 7, 7]               0
           Conv2d-63            [-1, 512, 7, 7]       2,359,296
      BatchNorm2d-64            [-1, 512, 7, 7]           1,024
             ReLU-65            [-1, 512, 7, 7]               0
       BasicBlock-66            [-1, 512, 7, 7]               0
AdaptiveAvgPool2d-67            [-1, 512, 1, 1]               0
           Linear-68                   [-1, 10]           5,130
================================================================
Total params: 11,181,642
Trainable params: 11,181,642
Non-trainable params: 0
----------------------------------------------------------------
Input size (MB): 0.57
Forward/backward pass size (MB): 62.79
Params size (MB): 42.65
Estimated Total Size (MB): 106.01
----------------------------------------------------------------
Epoch [1/15] Loss:0.5049 Acc:0.8185 LR:8.00e-04
Epoch [2/15] Loss:0.4266 Acc:0.8518 LR:8.00e-04
Epoch [3/15] Loss:0.4025 Acc:0.8587 LR:8.00e-04
Epoch [4/15] Loss:0.4242 Acc:0.8482 LR:8.00e-04
Epoch [5/15] Loss:0.4218 Acc:0.8467 LR:8.00e-04
Epoch [6/15] Loss:0.4418 Acc:0.8452 LR:8.00e-04
Epoch [7/15] Loss:0.2774 Acc:0.9031 LR:4.00e-04
Epoch [8/15] Loss:0.2507 Acc:0.9097 LR:4.00e-04
Epoch [9/15] Loss:0.2508 Acc:0.9100 LR:4.00e-04
Epoch [10/15] Loss:0.2547 Acc:0.9064 LR:4.00e-04
Epoch [11/15] Loss:0.2723 Acc:0.9085 LR:4.00e-04
Epoch [12/15] Loss:0.2482 Acc:0.9127 LR:2.00e-04
Epoch [13/15] Loss:0.2459 Acc:0.9181 LR:2.00e-04
Epoch [14/15] Loss:0.2618 Acc:0.9073 LR:2.00e-04
Epoch [15/15] Loss:0.2744 Acc:0.9121 LR:2.00e-04
```
### 4.4 两组实验对比汇总
组实验关键指标对比见下表：

表格

| 实验组别 | 最高测试准确率 | 最低测试损失 | 收敛表现 |
| --- | --- | --- | --- |
| 加载预训练权重（迁移学习） | 0.9343 | 0.2170 | 前期快速收敛，震荡幅度较小，最终精度更高，第 14 轮取得最优效果，触发早停机制 |
| 不加载预训练权重（从零训练） | 0.9181 | 0.2459 | 前 6 轮收敛缓慢，损失高；学习率下调后性能大幅跃升，整体精度低于迁移学习组 |
![01](assets/1.png)
![02](assets/2.png)
![03](assets/3.png)
## 五、实验分析

1. **ResNet 残差网络分析**
BasicBlock 内部封装跳跃 shortcut 连接，解决深度网络退化问题。网络不断加深时，残差通路可以将浅层特征传递到网络深层，保障深层网络能够有效训练。网络每经过一组残差块，通道数翻倍，特征图尺寸减半，逐步提取由简单到复杂的图像特征。
2. **迁移学习实验分析**
在小数据集条件下，迁移学习优势显著。预训练模型已经在大规模数据集学到图像边缘、纹理等通用底层特征，只需要小学习率微调即可快速在 Fashion‑MNIST 任务得到高精度结果。
没有预训练权重时，网络全部参数随机初始化，所有图像特征都需要从 0 开始学习。数据集样本有限，模型很难快速拟合，收敛速度慢，最终性能低于迁移学习方案。
3. **优化策略效果分析**
原始代码未做优化时训练后期损失震荡，模型难以收敛到理想精度。

- **数据增强**：随机水平翻转扩充训练样本分布，提升模型泛化能力；测试集不做随机变换，保证评估客观。
- **L2 权重衰减**：对参数增加惩罚，缓解小样本训练的过拟合震荡。
- **ReduceLROnPlateau 学习率调度**：当损失进入平台期，自动降低学习率，实现精细更新，解决后期 loss 来回抖动，帮助模型逼近最优解。
- **早停策略**：监控测试损失，性能不再提升就提前终止训练，保存最优 epoch 模型，避免过拟合，不直接使用最后一轮训练结果。

4. **混淆矩阵分析**
混淆矩阵对角线上样本数量大，代表大部分类别分类正确；少量视觉上较为接近的服饰类别会产生错分，属于模型正常现象。

## 六、实验总结与心得体会

本次实验完成 ResNet‑18 残差网络在 Fashion‑MNIST 数据集的分类任务，同时设置对照实验对比有无预训练权重的训练效果。
通过`torchsummary`打印网络结构，直观观察 ResNet‑18 的网络层次结构，理解 BasicBlock 残差块、shortcut 跳跃连接的作用，明白了残差连接解决深度网络退化的内在原理。

在训练调参过程中体会到小样本深度学习训练的难点：样本数量有限很容易发生过拟合。通过数据增强、L2 正则、学习率调度、早停策略多种手段共同优化，模型收敛质量得到明显改善。使用预训练权重迁移学习的模型测试准确率可以稳定达到 0.93 以上。

对照实验直观展现迁移学习的价值：小数据集场景，复用预训练得到的通用图像特征，能够加快收敛速度，提升模型最终精度；而从零随机初始化训练，收敛慢，性能存在明显差距。

本次实验掌握 PyTorch 加载预训练模型、修改输出层、数据集子集采样、训练‑测试流程编写、模型评估可视化的完整流程，加深对残差网络、迁移学习的理解，提升深度学习实践调参能力。
