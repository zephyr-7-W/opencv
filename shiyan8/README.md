# 实验八 自编码器图像重建

## 一、实验目的
1. 理解自编码器“编码—解码”的无监督学习思想，掌握瓶颈层（潜空间）的作用；
2. 能够使用 PyTorch 搭建全连接自编码器并完成 MNIST 手写数字图像的重建训练；
3. 在参考代码基础上，掌握训练/验证划分、学习率调度、早停、模型保存等工程化方法；
4. 对比全连接自编码器与卷积自编码器在重建质量、参数量与训练耗时上的差异；
5. 理解去噪自编码器（DAE）的原理，并使用 PSNR、SSIM 等指标定量评价重建效果；
6. 通过潜空间 PCA 可视化与隐空间插值，直观理解编码器学到的低维表示。

## 二、实验内容与步骤
（一）数据集加载
```python
import os
import json
import time
import random
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

import matplotlib
try:
    import google.colab  # Colab 内保留 inline 显示
    _IN_COLAB = True
except ImportError:
    matplotlib.use("Agg")  # 命令行环境不弹窗、只存图
    _IN_COLAB = False
import matplotlib.pyplot as plt
if not _IN_COLAB:
    plt.show = lambda *a, **k: None  # 非交互后端下 show 仅为占位
import pandas as pd

# 非 Notebook 环境（如命令行）没有 display，提供回退
try:
    display
except NameError:
    def display(obj):
        print(obj.to_string() if hasattr(obj, "to_string") else obj)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

# ---------------- 可改参数 ----------------
FAST = False               
SEED = 42
BATCH_SIZE = 64
LR = 1e-3
PATIENCE = 6
VAL_SIZE = 5000
MAX_TRAIN = None             # 快速模式下自动改为 4000

EPOCHS_COMPARE = 10          # 全连接 vs 卷积（瓶颈 32）
EPOCHS_REPRO = 20            # 复现参考结构（瓶颈 64）
EPOCHS_DENOISE = 30          # 去噪对照（瓶颈 64）
LATENT_COMPARE = 32
LATENT_REPRO = 64
NOISE_MIN, NOISE_MAX = 0.05, 0.30   # DAE 训练时随机噪声范围
VAL_NOISE = 0.2                      # DAE 验证/选优所用固定噪声
NOISE_LEVELS = [0.0, 0.1, 0.2, 0.3]  # 多噪声评估

DATA_DIR = os.environ.get("AE_DATA_DIR", "/content/data")
OUT_DIR = os.environ.get("AE_OUT_DIR", "/content/results")
os.makedirs(OUT_DIR, exist_ok=True)

if FAST:
    EPOCHS_COMPARE = 2
    EPOCHS_REPRO = 2
    EPOCHS_DENOISE = 2
    VAL_SIZE = 500
    MAX_TRAIN = 4000

# ---------------- 设备与种子 ----------------
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("使用设备:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

```python
100%|██████████| 9.91M/9.91M [00:00<00:00, 19.8MB/s]
100%|██████████| 28.9k/28.9k [00:00<00:00, 473kB/s]
100%|██████████| 1.65M/1.65M [00:00<00:00, 4.47MB/s]
100%|██████████| 4.54k/4.54k [00:00<00:00, 10.2MB/s]训练 55000 张，验证 5000 张，测试 10000 张

```

（二）模型、噪声与评价指标
1. LinearAE：全连接自编码器，瓶颈层用线性输出（便于插值）；
2. ConvAE：卷积自编码器，两次步长 2 卷积下采样、转置卷积上采样；
3. PSNR / SSIM：图像重建质量指标；
4. add_noise：对 [0,1] 图像加高斯噪声并截断。

```python
class LinearAE(nn.Module):
    def __init__(self, latent_dim=64, hidden_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 28 * 28), nn.Sigmoid(),
        )

    def encode(self, x):
        return self.encoder(x.flatten(1))

    def decode(self, z):
        return self.decoder(z).view(-1, 1, 28, 28)

    def forward(self, x):
        return self.decode(self.encode(x))


class ConvAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(inplace=True),
        )
        self.fc_enc = nn.Linear(32 * 7 * 7, latent_dim)
        self.fc_dec = nn.Linear(latent_dim, 32 * 7 * 7)
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(16, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.fc_enc(self.enc_conv(x).flatten(1))

    def decode(self, z):
        h = self.fc_dec(z).view(-1, 32, 7, 7)
        return self.dec_conv(h)

    def forward(self, x):
        return self.decode(self.encode(x))


def build_model(name, latent_dim):
    if name == "linear":
        return LinearAE(latent_dim)
    if name == "conv":
        return ConvAE(latent_dim)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def add_noise(x, std):
    if std <= 0:
        return x
    return torch.clamp(x + torch.randn_like(x) * std, 0.0, 1.0)


def psnr(pred, target, data_range=1.0):
    mse = F.mse_loss(pred, target)
    if mse.item() <= 1e-12:
        return 100.0
    return float(10.0 * torch.log10(data_range ** 2 / mse))


def _gaussian_window(size=11, sigma=1.5, channels=1, device=None):
    coords = torch.arange(size, dtype=torch.float32, device=device)
    g = torch.exp(-((coords - size // 2) ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).expand(channels, 1, size, size).contiguous()


def ssim(pred, target, data_range=1.0, window=None):
    channels = pred.shape[1]
    if window is None or window.shape[0] != channels:
        window = _gaussian_window(channels=channels, device=pred.device)
    pad = window.shape[-1] // 2
    mu_x = F.conv2d(pred, window, groups=channels, padding=pad)
    mu_y = F.conv2d(target, window, groups=channels, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sx2 = F.conv2d(pred * pred, window, groups=channels, padding=pad) - mu_x2
    sy2 = F.conv2d(target * target, window, groups=channels, padding=pad) - mu_y2
    sxy = F.conv2d(pred * target, window, groups=channels, padding=pad) - mu_xy
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    num = (2 * mu_xy + c1) * (2 * sxy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sx2 + sy2 + c2)
    return float((num / den).mean())
```

（三）训练与评估
通用训练函数支持三种噪声模式：
- noise_std=0：普通自编码器（干净输入、干净目标）；
- noise_std=0.2：固定强度去噪；
- random_noise=(0.05,0.3)：每个 batch 随机采样噪声强度（DAE 对照）。
验证选优的噪声可单独指定（普通 AE 用干净验证，DAE 用 σ=0.2 含噪验证）。

```python
def evaluate_loader(model, loader, noise_std=0.0):
    """在 DataLoader 上评估；输入可加噪，目标始终为干净图。"""
    model.eval()
    mse_sum, psnr_list, ssim_list, n = 0.0, [], [], 0
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device)
            noisy = add_noise(x, noise_std)
            rec = model(noisy)
            mse_sum += F.mse_loss(rec, x, reduction="sum").item()
            psnr_list.append(psnr(rec, x))
            ssim_list.append(ssim(rec, x))
            n += x.size(0)
    return {
        "mse": mse_sum / (n * 28 * 28),
        "psnr": float(np.mean(psnr_list)),
        "ssim": float(np.mean(ssim_list)),
    }


def train_model(model, train_loader, val_loader, epochs, tag,
                noise_std=0.0, random_noise=None, val_noise=None,
                lr=LR, patience=PATIENCE, save=True):
    """训练并返回 history；自动早停、学习率衰减、保存最佳权重。"""
    if val_noise is None:
        val_noise = noise_std

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5)
    criterion = nn.MSELoss()

    history = {"train_loss": [], "val_loss": [], "val_psnr": [], "val_ssim": []}
    best_val, best_state, bad = float("inf"), None, 0
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for x, _ in train_loader:
            x = x.to(device)
            if random_noise is not None:
                std = float(torch.empty(1).uniform_(random_noise[0], random_noise[1]).item())
                noisy = add_noise(x, std)
            else:
                noisy = add_noise(x, noise_std)

            optimizer.zero_grad()
            rec = model(noisy)
            loss = criterion(rec, x)   # 去噪时目标是干净图 x
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)

        train_loss = running / len(train_loader.dataset)
        val_m = evaluate_loader(model, val_loader, val_noise)
        scheduler.step(val_m["mse"])

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_m["mse"])
        history["val_psnr"].append(val_m["psnr"])
        history["val_ssim"].append(val_m["ssim"])

        print(f"[{tag}] E{epoch+1:02d}/{epochs} train={train_loss:.5f} "
              f"val_mse={val_m['mse']:.5f} PSNR={val_m['psnr']:.2f} "
              f"SSIM={val_m['ssim']:.4f} lr={optimizer.param_groups[0]['lr']:.2e}")

        if val_m["mse"] < best_val - 1e-6:
            best_val = val_m["mse"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[{tag}] 早停：连续 {patience} 轮未改善。")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        if save:
            os.makedirs(os.path.join(OUT_DIR, tag), exist_ok=True)
            torch.save(best_state, os.path.join(OUT_DIR, tag, "best_model.pt"))

    history["train_time_sec"] = time.time() - t0
    history["best_val_mse"] = best_val
    return history
```

（四）全连接自编码器与卷积自编码器对比

**结果说明：** 在瓶颈维度均为 31、训练 10 轮、学习率与数据划分完全相同的条件下，全连接自编码器（LinearAE）参数量为 209,968，测试集 MSE 为 0.00710、PSNR 为 21.53 dB、SSIM 为 0.9324；卷积自编码器（ConvAE）参数量仅为 111,521，约为前者的 53%，而测试集 MSE 降至 0.00493、PSNR 提升至 23.11 dB、SSIM 提升至 0.9588。

这表明卷积结构在参数量更少的情况下取得了更好的重建质量。其原因在于：MNIST 图像具有明显的局部空间结构（笔画、拐角、闭合区域等），卷积核通过局部感受野和权值共享提取边缘与形状特征，并在空间上保持邻接关系；而全连接网络先将 27×28 图像拉平为 784 维向量，破坏了像素间的二维邻接结构，需要用更多参数去记忆空间关系。需要说明的是，卷积网络虽然参数更少，但卷积运算的计算量更大，在 CPU 上单个 epoch 的耗时通常高于全连接网络，因此 “参数少” 并不等同于 “训练更快”。

```python
compare_results = []
compare_models = {}
x_test = get_first_batch(test_loader)

for name in ["linear", "conv"]:
    set_seed()
    model = build_model(name, LATENT_COMPARE).to(device)
    n_params = count_params(model)
    print(f"\n===== {name} | 参数量 {n_params:,} | 瓶颈 {LATENT_COMPARE} =====")
    hist = train_model(model, train_loader, val_loader, EPOCHS_COMPARE,
                      tag=f"compare_{name}", noise_std=0.0)
    test_m = evaluate_loader(model, test_loader, 0.0)
    print(f"[测试] MSE={test_m['mse']:.5f} PSNR={test_m['psnr']:.2f} "
          f"SSIM={test_m['ssim']:.4f}")

    plot_loss(hist, f"{name} training loss", f"compare_{name}_loss.png")
    plot_reconstruction(model, x_test, 0.0, f"{name} reconstruction",
                        f"compare_{name}_recon.png")
    plot_latent_pca(model, test_loader, f"compare_{name}_pca.png")
    plot_interpolation(model, x_test, f"compare_{name}_interp.png")

    compare_results.append({
        "model": name, "latent": LATENT_COMPARE, "epochs": len(hist["train_loss"]),
        "params": n_params, "time_s": round(hist["train_time_sec"], 1),
        **{k: round(v, 5) for k, v in test_m.items()},
    })
    compare_models[name] = model

df_cmp = pd.DataFrame(compare_results)
print("\n全连接 vs 卷积汇总：")
display(df_cmp)

# 柱状图
labels = df_cmp["model"].tolist()
xpos = np.arange(len(labels))
fig, ax1 = plt.subplots(figsize=(7, 4.8))
b1 = ax1.bar(xpos - 0.2, df_cmp["psnr"], 0.4, label="PSNR(dB)", color="#4C78A8")
ax1.set_ylabel("PSNR (dB)"); ax1.set_ylim(0, df_cmp["psnr"].max() * 1.18)
ax2 = ax1.twinx()
b2 = ax2.bar(xpos + 0.2, df_cmp["ssim"], 0.4, label="SSIM", color="#F58518")
ax2.set_ylabel("SSIM"); ax2.set_ylim(0, 1.15)
ax1.set_xticks(xpos); ax1.set_xticklabels(labels)
ax1.set_title("Linear AE vs Conv AE")
for r, v in zip(b1, df_cmp["psnr"]):
    ax1.text(r.get_x() + r.get_width()/2, v + 0.2, f"{v:.2f}", ha="center", fontsize=9)
for r, v in zip(b2, df_cmp["ssim"]):
    ax2.text(r.get_x() + r.get_width()/2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)
fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
fig.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(os.path.join(OUT_DIR, "comparison.png"), dpi=150)
plt.show(); plt.close(fig)
df_cmp.to_csv(os.path.join(OUT_DIR, "comparison.csv"), index=False, encoding="utf-8-sig")
```

```python
===== linear | 参数量 209,968 | 瓶颈 32 =====
[compare_linear] E01/10 train=0.03731 val_mse=0.01961 PSNR=17.08 SSIM=0.7938 lr=1.00e-03
[compare_linear] E02/10 train=0.01569 val_mse=0.01346 PSNR=18.72 SSIM=0.8621 lr=1.00e-03
[compare_linear] E03/10 train=0.01208 val_mse=0.01122 PSNR=19.51 SSIM=0.8829 lr=1.00e-03
[compare_linear] E04/10 train=0.01049 val_mse=0.01001 PSNR=20.00 SSIM=0.8973 lr=1.00e-03
[compare_linear] E05/10 train=0.00948 val_mse=0.00921 PSNR=20.37 SSIM=0.9072 lr=1.00e-03
[compare_linear] E06/10 train=0.00873 val_mse=0.00855 PSNR=20.70 SSIM=0.9125 lr=1.00e-03
[compare_linear] E07/10 train=0.00819 val_mse=0.00818 PSNR=20.89 SSIM=0.9177 lr=1.00e-03
[compare_linear] E08/10 train=0.00782 val_mse=0.00779 PSNR=21.10 SSIM=0.9227 lr=1.00e-03
[compare_linear] E09/10 train=0.00754 val_mse=0.00758 PSNR=21.22 SSIM=0.9244 lr=1.00e-03
[compare_linear] E10/10 train=0.00731 val_mse=0.00740 PSNR=21.32 SSIM=0.9291 lr=1.00e-03
[测试] MSE=0.00710 PSNR=21.53 SSIM=0.9324
```
![01](assets/01.png)
![02](assets/02.png)
![03](assets/03.png)
![04](assets/04.png)

```python
===== conv | 参数量 111,521 | 瓶颈 32 =====
[compare_conv] E01/10 train=0.03446 val_mse=0.01053 PSNR=19.79 SSIM=0.9019 lr=1.00e-03
[compare_conv] E02/10 train=0.00872 val_mse=0.00770 PSNR=21.15 SSIM=0.9270 lr=1.00e-03
[compare_conv] E03/10 train=0.00712 val_mse=0.00670 PSNR=21.76 SSIM=0.9400 lr=1.00e-03
[compare_conv] E04/10 train=0.00641 val_mse=0.00622 PSNR=22.08 SSIM=0.9456 lr=1.00e-03
[compare_conv] E05/10 train=0.00598 val_mse=0.00586 PSNR=22.34 SSIM=0.9493 lr=1.00e-03
[compare_conv] E06/10 train=0.00569 val_mse=0.00563 PSNR=22.51 SSIM=0.9517 lr=1.00e-03
[compare_conv] E07/10 train=0.00548 val_mse=0.00544 PSNR=22.66 SSIM=0.9533 lr=1.00e-03
[compare_conv] E08/10 train=0.00532 val_mse=0.00532 PSNR=22.75 SSIM=0.9553 lr=1.00e-03
[compare_conv] E09/10 train=0.00518 val_mse=0.00519 PSNR=22.86 SSIM=0.9564 lr=1.00e-03
[compare_conv] E10/10 train=0.00507 val_mse=0.00510 PSNR=22.94 SSIM=0.9571 lr=1.00e-03
[测试] MSE=0.00493 PSNR=23.11 SSIM=0.9588
```

![05](assets/05.png)
![06](assets/06.png)
![07](assets/07.png)
![08](assets/08.png)


（五）复现参考结构

**结果说明：** 采用与参考代码一致的全连接结构，将瓶颈维度提升至 64 并训练 20 轮，模型参数量为 218,192。训练过程中验证集 MSE 由第 1 轮的 0.01792 持续下降至第 20 轮的 0.00383，验证 PSNR 由 17.47 dB 提升至 24.18 dB；最终在独立测试集上取得 MSE 0.00361、PSNR 24.47 dB、SSIM 0.9585。

与瓶颈 32、训练 10 轮的结果相比，瓶颈 64 的重建误差更低、PSNR 更高，说明更大的潜空间能够保留更多手写数字的细节信息。但需要注意，这两组实验的瓶颈维度和训练轮数同时发生了变化，因此不能把性能提升单独归因于瓶颈维度；若要严格验证瓶颈维度的影响，应固定轮数、学习率和数据划分，仅改变 latent_dim。此外，随着容量增大，模型在训练后期的验证损失下降趋缓，需要结合早停和学习率衰减防止过拟合。

```python
set_seed()
model_repro = build_model("linear", LATENT_REPRO).to(device)
print(f"参数量 {count_params(model_repro):,}")
hist_repro = train_model(model_repro, train_loader, val_loader, EPOCHS_REPRO,
                         tag="repro_linear64", noise_std=0.0)
repro_m = evaluate_loader(model_repro, test_loader, 0.0)
print(f"[测试] MSE={repro_m['mse']:.5f} PSNR={repro_m['psnr']:.2f} "
      f"SSIM={repro_m['ssim']:.4f}")
plot_loss(hist_repro, "Linear AE (latent=64) loss", "repro_loss.png")
plot_reconstruction(model_repro, x_test, 0.0, "Reconstruction", "repro_recon.png")
plot_latent_pca(model_repro, test_loader, "repro_pca.png")
plot_interpolation(model_repro, x_test, "repro_interp.png")
```
```python
参数量 218,192
[repro_linear64] E01/20 train=0.03554 val_mse=0.01792 PSNR=17.47 SSIM=0.8090 lr=1.00e-03
[repro_linear64] E02/20 train=0.01419 val_mse=0.01192 PSNR=19.25 SSIM=0.8723 lr=1.00e-03
[repro_linear64] E03/20 train=0.01047 val_mse=0.00942 PSNR=20.27 SSIM=0.8985 lr=1.00e-03
[repro_linear64] E04/20 train=0.00857 val_mse=0.00795 PSNR=21.01 SSIM=0.9132 lr=1.00e-03
[repro_linear64] E05/20 train=0.00741 val_mse=0.00709 PSNR=21.51 SSIM=0.9219 lr=1.00e-03
[repro_linear64] E06/20 train=0.00663 val_mse=0.00640 PSNR=21.96 SSIM=0.9289 lr=1.00e-03
[repro_linear64] E07/20 train=0.00607 val_mse=0.00595 PSNR=22.27 SSIM=0.9319 lr=1.00e-03
[repro_linear64] E08/20 train=0.00562 val_mse=0.00553 PSNR=22.58 SSIM=0.9380 lr=1.00e-03
[repro_linear64] E09/20 train=0.00527 val_mse=0.00524 PSNR=22.81 SSIM=0.9404 lr=1.00e-03
[repro_linear64] E10/20 train=0.00498 val_mse=0.00499 PSNR=23.03 SSIM=0.9446 lr=1.00e-03
[repro_linear64] E11/20 train=0.00475 val_mse=0.00480 PSNR=23.21 SSIM=0.9471 lr=1.00e-03
[repro_linear64] E12/20 train=0.00455 val_mse=0.00456 PSNR=23.43 SSIM=0.9489 lr=1.00e-03
[repro_linear64] E13/20 train=0.00438 val_mse=0.00441 PSNR=23.57 SSIM=0.9495 lr=1.00e-03
[repro_linear64] E14/20 train=0.00422 val_mse=0.00428 PSNR=23.70 SSIM=0.9521 lr=1.00e-03
[repro_linear64] E15/20 train=0.00409 val_mse=0.00424 PSNR=23.74 SSIM=0.9508 lr=1.00e-03
[repro_linear64] E16/20 train=0.00397 val_mse=0.00404 PSNR=23.96 SSIM=0.9539 lr=1.00e-03
[repro_linear64] E17/20 train=0.00387 val_mse=0.00398 PSNR=24.02 SSIM=0.9558 lr=1.00e-03
[repro_linear64] E18/20 train=0.00378 val_mse=0.00389 PSNR=24.12 SSIM=0.9558 lr=1.00e-03
[repro_linear64] E19/20 train=0.00371 val_mse=0.00377 PSNR=24.25 SSIM=0.9562 lr=1.00e-03
[repro_linear64] E20/20 train=0.00363 val_mse=0.00383 PSNR=24.18 SSIM=0.9583 lr=1.00e-03
[测试] MSE=0.00361 PSNR=24.47 SSIM=0.9585
```

![09](assets/09.png)
![10](assets/10.png)
![11](assets/11.png)
![12](assets/12.png)

（六）去噪自编码器对照

**结果说明：** 普通自编码器以干净图像为输入、干净图像为重建目标；去噪自编码器（DAE）在每个 batch 中随机采样 σ∈[0.05, 0.30] 的高斯噪声并加到输入上，而重建目标仍为干净图像，从而迫使网络学习 “从受扰输入中恢复干净结构” 的能力。

训练结束时，普通 AE 在干净验证集上的 MSE 为 0.00329、PSNR 为 24.85 dB、SSIM 为 0.9624；DAE 在 σ=0.2 的含噪验证集上的 MSE 为 0.00586、PSNR 为 22.33 dB、SSIM 为 0.9326。需要强调的是，这两个验证指标的输入噪声条件不同（前者为干净输入，后者为 σ=0.2 含噪输入），不能直接据此判断二者优劣。公平比较应在同一测试集、同一噪声水平下分别评估两个模型。

```python
denoise_models = {}
denoise_hist = {}

# 7.1 普通 AE
set_seed()
m_plain = build_model("linear", LATENT_REPRO).to(device)
h_plain = train_model(m_plain, train_loader, val_loader, EPOCHS_DENOISE,
                       tag="denoise_plain", noise_std=0.0, val_noise=0.0)
denoise_models["plain"] = m_plain
denoise_hist["plain"] = h_plain

# 7.2 去噪 AE（随机噪声）
set_seed()
m_den = build_model("linear", LATENT_REPRO).to(device)
h_den = train_model(m_den, train_loader, val_loader, EPOCHS_DENOISE,
                    tag="denoise_dae", random_noise=(NOISE_MIN, NOISE_MAX),
                    val_noise=VAL_NOISE)
denoise_models["denoise"] = m_den
denoise_hist["denoise"] = h_den

# 训练过程损失对比
plt.figure(figsize=(7, 4.2))
plt.plot(h_plain["val_loss"], "o-", ms=3, label="Plain AE val MSE")
plt.plot(h_den["val_loss"], "s-", ms=3, label="Denoising AE val MSE")
plt.xlabel("Epoch"); plt.ylabel("Val MSE"); plt.title("Validation loss")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "denoise_train_loss.png"), dpi=150)
plt.show(); plt.close()
```

```python
[denoise_plain] E01/30 train=0.03554 val_mse=0.01792 PSNR=17.47 SSIM=0.8090 lr=1.00e-03
[denoise_plain] E02/30 train=0.01419 val_mse=0.01192 PSNR=19.25 SSIM=0.8723 lr=1.00e-03
[denoise_plain] E03/30 train=0.01047 val_mse=0.00942 PSNR=20.27 SSIM=0.8985 lr=1.00e-03
[denoise_plain] E04/30 train=0.00857 val_mse=0.00795 PSNR=21.01 SSIM=0.9132 lr=1.00e-03
[denoise_plain] E05/30 train=0.00741 val_mse=0.00709 PSNR=21.51 SSIM=0.9219 lr=1.00e-03
[denoise_plain] E06/30 train=0.00663 val_mse=0.00640 PSNR=21.96 SSIM=0.9289 lr=1.00e-03
[denoise_plain] E07/30 train=0.00607 val_mse=0.00595 PSNR=22.27 SSIM=0.9319 lr=1.00e-03
[denoise_plain] E08/30 train=0.00562 val_mse=0.00553 PSNR=22.58 SSIM=0.9380 lr=1.00e-03
[denoise_plain] E09/30 train=0.00527 val_mse=0.00524 PSNR=22.81 SSIM=0.9404 lr=1.00e-03
[denoise_plain] E10/30 train=0.00498 val_mse=0.00499 PSNR=23.03 SSIM=0.9446 lr=1.00e-03
[denoise_plain] E11/30 train=0.00475 val_mse=0.00480 PSNR=23.21 SSIM=0.9471 lr=1.00e-03
[denoise_plain] E12/30 train=0.00455 val_mse=0.00456 PSNR=23.43 SSIM=0.9489 lr=1.00e-03
[denoise_plain] E13/30 train=0.00438 val_mse=0.00441 PSNR=23.57 SSIM=0.9495 lr=1.00e-03
[denoise_plain] E14/30 train=0.00422 val_mse=0.00428 PSNR=23.70 SSIM=0.9521 lr=1.00e-03
[denoise_plain] E15/30 train=0.00409 val_mse=0.00424 PSNR=23.74 SSIM=0.9508 lr=1.00e-03
[denoise_plain] E16/30 train=0.00397 val_mse=0.00404 PSNR=23.96 SSIM=0.9539 lr=1.00e-03
[denoise_plain] E17/30 train=0.00387 val_mse=0.00398 PSNR=24.02 SSIM=0.9558 lr=1.00e-03
[denoise_plain] E18/30 train=0.00378 val_mse=0.00389 PSNR=24.12 SSIM=0.9558 lr=1.00e-03
[denoise_plain] E19/30 train=0.00371 val_mse=0.00377 PSNR=24.25 SSIM=0.9562 lr=1.00e-03
[denoise_plain] E20/30 train=0.00363 val_mse=0.00383 PSNR=24.18 SSIM=0.9583 lr=1.00e-03
[denoise_plain] E21/30 train=0.00356 val_mse=0.00364 PSNR=24.41 SSIM=0.9586 lr=1.00e-03
[denoise_plain] E22/30 train=0.00350 val_mse=0.00358 PSNR=24.47 SSIM=0.9579 lr=1.00e-03
[denoise_plain] E23/30 train=0.00345 val_mse=0.00359 PSNR=24.47 SSIM=0.9580 lr=1.00e-03
[denoise_plain] E24/30 train=0.00340 val_mse=0.00353 PSNR=24.54 SSIM=0.9602 lr=1.00e-03
[denoise_plain] E25/30 train=0.00337 val_mse=0.00353 PSNR=24.54 SSIM=0.9603 lr=1.00e-03
[denoise_plain] E26/30 train=0.00333 val_mse=0.00340 PSNR=24.71 SSIM=0.9618 lr=1.00e-03
[denoise_plain] E27/30 train=0.00328 val_mse=0.00340 PSNR=24.70 SSIM=0.9602 lr=1.00e-03
[denoise_plain] E28/30 train=0.00325 val_mse=0.00333 PSNR=24.79 SSIM=0.9604 lr=1.00e-03
[denoise_plain] E29/30 train=0.00322 val_mse=0.00333 PSNR=24.80 SSIM=0.9602 lr=1.00e-03
[denoise_plain] E30/30 train=0.00319 val_mse=0.00329 PSNR=24.85 SSIM=0.9624 lr=1.00e-03
[denoise_dae] E01/30 train=0.04038 val_mse=0.02301 PSNR=16.39 SSIM=0.7620 lr=1.00e-03
[denoise_dae] E02/30 train=0.01865 val_mse=0.01571 PSNR=18.05 SSIM=0.8327 lr=1.00e-03
[denoise_dae] E03/30 train=0.01395 val_mse=0.01326 PSNR=18.78 SSIM=0.8654 lr=1.00e-03
[denoise_dae] E04/30 train=0.01166 val_mse=0.01101 PSNR=19.59 SSIM=0.8791 lr=1.00e-03
[denoise_dae] E05/30 train=0.01035 val_mse=0.01006 PSNR=19.99 SSIM=0.8872 lr=1.00e-03
[denoise_dae] E06/30 train=0.00952 val_mse=0.00936 PSNR=20.30 SSIM=0.8948 lr=1.00e-03
[denoise_dae] E07/30 train=0.00879 val_mse=0.00877 PSNR=20.59 SSIM=0.9030 lr=1.00e-03
[denoise_dae] E08/30 train=0.00836 val_mse=0.00861 PSNR=20.66 SSIM=0.8969 lr=1.00e-03
[denoise_dae] E09/30 train=0.00788 val_mse=0.00786 PSNR=21.06 SSIM=0.9066 lr=1.00e-03
[denoise_dae] E10/30 train=0.00759 val_mse=0.00758 PSNR=21.21 SSIM=0.9146 lr=1.00e-03
[denoise_dae] E11/30 train=0.00726 val_mse=0.00754 PSNR=21.24 SSIM=0.9128 lr=1.00e-03
[denoise_dae] E12/30 train=0.00713 val_mse=0.00729 PSNR=21.39 SSIM=0.9147 lr=1.00e-03
[denoise_dae] E13/30 train=0.00688 val_mse=0.00714 PSNR=21.48 SSIM=0.9167 lr=1.00e-03
[denoise_dae] E14/30 train=0.00679 val_mse=0.00694 PSNR=21.60 SSIM=0.9225 lr=1.00e-03
[denoise_dae] E15/30 train=0.00661 val_mse=0.00691 PSNR=21.62 SSIM=0.9246 lr=1.00e-03
[denoise_dae] E16/30 train=0.00641 val_mse=0.00675 PSNR=21.72 SSIM=0.9225 lr=1.00e-03
[denoise_dae] E17/30 train=0.00646 val_mse=0.00655 PSNR=21.85 SSIM=0.9222 lr=1.00e-03
[denoise_dae] E18/30 train=0.00638 val_mse=0.00653 PSNR=21.87 SSIM=0.9272 lr=1.00e-03
[denoise_dae] E19/30 train=0.00619 val_mse=0.00658 PSNR=21.83 SSIM=0.9221 lr=1.00e-03
[denoise_dae] E20/30 train=0.00613 val_mse=0.00635 PSNR=21.98 SSIM=0.9283 lr=1.00e-03
[denoise_dae] E21/30 train=0.00613 val_mse=0.00620 PSNR=22.08 SSIM=0.9286 lr=1.00e-03
[denoise_dae] E22/30 train=0.00600 val_mse=0.00621 PSNR=22.08 SSIM=0.9272 lr=1.00e-03
[denoise_dae] E23/30 train=0.00600 val_mse=0.00622 PSNR=22.08 SSIM=0.9294 lr=1.00e-03
[denoise_dae] E24/30 train=0.00587 val_mse=0.00605 PSNR=22.19 SSIM=0.9298 lr=1.00e-03
[denoise_dae] E25/30 train=0.00585 val_mse=0.00607 PSNR=22.18 SSIM=0.9310 lr=1.00e-03
[denoise_dae] E26/30 train=0.00587 val_mse=0.00610 PSNR=22.15 SSIM=0.9292 lr=1.00e-03
[denoise_dae] E27/30 train=0.00576 val_mse=0.00595 PSNR=22.27 SSIM=0.9321 lr=1.00e-03
[denoise_dae] E28/30 train=0.00566 val_mse=0.00591 PSNR=22.29 SSIM=0.9301 lr=1.00e-03
[denoise_dae] E29/30 train=0.00565 val_mse=0.00588 PSNR=22.32 SSIM=0.9311 lr=1.00e-03
[denoise_dae] E30/30 train=0.00561 val_mse=0.00586 PSNR=22.33 SSIM=0.9326 lr=1.00e-03
```

![13](assets/13.png)

模型	输入噪声 σ	MSE	PSNR(dB)	SSIM
普通 AE（无噪训练）	0.0	0.00317	25.04	0.9642
去噪 AE（加噪训练）	0.0	0.00392	24.11	0.9610
普通 AE（无噪训练）	0.1	0.00630	22.04	0.8833
去噪 AE（加噪训练）	0.1	0.00425	23.75	0.9554
普通 AE（无噪训练）	0.2	0.01401	18.56	0.7642
去噪 AE（加噪训练）	0.2	0.00562	22.54	0.9357
普通 AE（无噪训练）	0.3	0.02513	16.01	0.6643
去噪 AE（加噪训练）	0.3	0.00823	20.88	0.8965

## 三、实验结论
1. **自编码器能够有效完成 MNIST 手写数字的压缩与重建。** 全连接自编码器在瓶颈维度为 32、训练 10 轮后，测试集 PSNR 达到 21.53 dB、SSIM 达到 0.9324；将瓶颈提升至 64 并训练 20 轮后，PSNR 进一步达到 24.47 dB、SSIM 达到 0.9585，说明潜空间维度和训练充分程度会直接影响重建质量。
2. **卷积结构在图像重建任务上具有明显的参数效率优势。** 在相同瓶颈维度和训练轮数下，ConvAE 参数量为 111,521，仅为 LinearAE（209,968）的约 53%，但测试 MSE 由 0.00710 降至 0.00493，PSNR 提高 1.58 dB，SSIM 提高 0.0264。这得益于卷积的局部感受野、权值共享以及对二维空间结构的保留。
3. **更大的瓶颈维度有助于保留细节，但需配合正则化与早停。** 瓶颈 64 的重建效果优于瓶颈 32，但由于两组实验的训练轮数不同，不能单独将提升归因于维度；实际选择时应在重建精度、参数量和过拟合风险之间权衡，并通过验证集损失、学习率衰减和早停控制训练过程。
4. **去噪自编码器显著提升了对噪声的鲁棒性。** 在干净输入下，普通 AE 的重建指标略好；当输入加入较强高斯噪声后，普通 AE 的 PSNR、SSIM 快速下降，而 DAE 仍能保持较好的重建效果。这表明 “加噪输入 — 干净目标” 的训练方式使网络学习到更本质的图像结构，而不是简单记忆输入。