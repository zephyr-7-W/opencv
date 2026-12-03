# 实验六：基于 Inception-v3 的 Fashion-MNIST 图像分类实验

## 一、实验目的

1. 熟悉PyTorch深度学习框架的基本使用方法，掌握图像数据集的加载和预处理方法。

2. 理解Inception-v3卷积神经网络的基本结构和图像分类原理。

3. 掌握预训练模型的加载方法，理解迁移学习在图像分类任务中的应用。

4. 掌握神经网络模型的训练过程，包括损失计算、反向传播和参数优化。

5. 学会使用测试集对模型进行评价，掌握准确率和损失值的计算方法。

## 二、实验步骤

1. 导入相关库

导入PyTorch、Torchvision、NumPy等实验所需的库，为数据处理、模型构建和训练做好准备。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np

batch_size = 16
epochs = 10
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)
```

2. 数据集加载与预处理

使用FashionMNIST分别加载训练集和测试集。

```python
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

train_full = datasets.FashionMNIST(
    'data',
    train=True,
    download=True,
    transform=transform
)

test_full = datasets.FashionMNIST(
    'data',
    train=False,
    download=True,
    transform=transform
)

n = 100
rng = np.random.default_rng(42)

train_idx = rng.choice(
    len(train_full),
    len(train_full) // n,
    replace=False
)

test_idx = rng.choice(
    len(test_full),
    len(test_full) // n,
    replace=False
)

train_loader = torch.utils.data.DataLoader(
    Subset(train_full, train_idx),
    batch_size=batch_size,
    shuffle=True
)

test_dataset = Subset(test_full, test_idx)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=False
)
```

3. Inception-v3模型构建

加载Inception-v3预训练模型，并将原有的分类层修改为10分类输出层，随后设置Adam优化器和学习率。

```python
model = models.inception_v3(
    weights=models.Inception_V3_Weights.DEFAULT
)

# Replace the original classification layer
model.fc = nn.Linear(
    model.fc.in_features,
    10
)

model = model.to(device)

# Adam optimizer: update all trainable parameters
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-4
)
```

4. 模型训练与测试

实现模型训练、反向传播、参数更新以及测试集性能评价。

```python
accs = []
losses = []

for epoch in range(epochs):

    # -------- Training --------
    model.train()

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()

        outputs = model(x)

        # Inception-v3 returns InceptionOutputs
        # during training when auxiliary logits are enabled.
        out = outputs.logits

        loss = F.cross_entropy(out, y)

        loss.backward()
        optimizer.step()

    # -------- Testing --------
    model.eval()

    correct = 0
    total_loss = 0.0

    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            # In evaluation mode, Inception-v3
            # returns a Tensor directly.
            out = model(x)

            loss = F.cross_entropy(out, y)

            total_loss += loss.item()

            correct += (
                out.argmax(dim=1) == y
            ).sum().item()

    acc = correct / len(test_dataset)
    avg_loss = total_loss / len(test_loader)

    accs.append(acc)
    losses.append(avg_loss)

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {avg_loss:.4f} "
        f"Accuracy: {acc:.4f}"
    )

print("Training completed!")
```
其中，model.train() 和 model.eval()分别用于切换训练模式和测试模式；loss.backward()用于计算梯度；optimizer.step()用于更新模型参数。

运行结果如下：
```python
Epoch [1/10] Loss: 1.1662 Accuracy: 0.7100
Epoch [2/10] Loss: 0.5981 Accuracy: 0.8200
Epoch [3/10] Loss: 0.6194 Accuracy: 0.7800
Epoch [4/10] Loss: 0.5977 Accuracy: 0.8200
Epoch [5/10] Loss: 0.7436 Accuracy: 0.7600
Epoch [6/10] Loss: 0.6463 Accuracy: 0.7600
Epoch [7/10] Loss: 0.6326 Accuracy: 0.8100
Epoch [8/10] Loss: 0.7830 Accuracy: 0.7600
Epoch [9/10] Loss: 0.5025 Accuracy: 0.8400
Epoch [10/10] Loss: 0.5547 Accuracy: 0.8000
Training completed!
```
## 三、实验小结
1. 本次实验使用PyTorch深度学习框架，基于预训练的Inception-v3卷积神经网络完成了Fashion-MNIST服装图像分类任务。

2. 在实验过程中，通过损失函数计算分类误差，利用反向传播计算梯度，并通过优化器更新模型参数。最后使用测试集对模型进行评估，根据损失值和分类准确率分析模型的分类效果。

3. 从实验结果来看，模型经过10轮训练后，测试准确率最高达到84%，最终一轮测试准确率为80%，最终损失值为0.5547。实验结果表明，利用预训练模型进行迁移学习，可以将已有模型的特征提取能力应用于新的图像分类任务，在一定程度上提高模型的分类效果。

## 四、实验中遇到的问题及解决方法
模型训练速度较慢，运行过程中出现KeyboardInterrupt。

在最初运行模型时，由于Inception-v3网络结构较复杂，输入图像尺寸较大，训练过程需要较多的计算资源，导致反向传播阶段运行时间较长，甚至出现KeyboardInterrupt中断。

解决方法：在实验过程中，曾尝试冻结预训练模型的特征提取层以降低计算量，最终又使用了GPU，采用全模型训练方式，对所有可训练参数进行优化。

