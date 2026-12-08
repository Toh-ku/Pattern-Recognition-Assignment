# CAR-PRF：基于通道自适应激活整流与双空间原型残差融合的免训练分布外检测

---

## 1. 目录结构

```text
code/
├── pyproject.toml         # uv 依赖与 PyTorch CUDA 12.4 索引配置
├── download_datasets.py   # 基准数据集下载脚本（CIFAR-10/100 走国内百度镜像源）
├── models.py              # 标准 CIFAR ResNet-18 骨干网络（支持倒数第二层特征提取）
├── train_backbone.py      # GPU 显存常驻加速训练脚本（CIFAR-10 / CIFAR-100）
├── ood_methods.py         # 7 种基线（MSP/MaxLogit/Energy/ReAct/ASH-S/KNN/ViM）与 CAR-PRF 实现
├── evaluate.py            # 主对比实验、7 组消融实验、4 组超参敏感性及 t-SNE 评测脚本
├── plot_figures.py        # 生成论文全部 5 张高清矢量 PDF 图表至 ../paper/figures/
├── checkpoints/           # 训练好的模型权重（resnet18_cifar10.pt, resnet18_cifar100.pt）
├── results/               # 评测输出（train_summary.json, eval_results.json, plot_data.npz）
└── data/                  # 基准数据集缓存目录（运行 download_datasets.py 后生成）
```

---

## 2. 环境配置

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 虚拟环境与依赖（推荐 Python 3.10–3.12，配备 NVIDIA GPU 与 CUDA 12.4 环境）：

```powershell
# 在 code/ 目录下同步全部依赖（包含 PyTorch 2.6+cu124、scikit-learn、matplotlib 等）
uv sync
```

测试硬件参考：单张 NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)，PyTorch 2.6.0+cu124。

---

## 3. 完整复现步骤

在 `code/` 目录下依次执行以下命令即可完整复现论文中的全部表格与插图：

### 步骤 1：准备基准数据集
```powershell
uv run python download_datasets.py
```
- CIFAR-10 与 CIFAR-100 默认通过国内百度飞桨镜像源（`dataset.bj.bcebos.com`）高速下载并解压至 `./data/`。
- 同时下载 SVHN、FashionMNIST 与 KMNIST 作为 Far-OOD 评测集。

### 步骤 2：训练分布内（ID）骨干模型
```powershell
uv run python train_backbone.py --epochs 60 --batch_size 256
```
- 在 CIFAR-10 与 CIFAR-100 上分别训练 ResNet-18（SGD + 余弦退火，60 epochs，混合精度 AMP + GPU 数据增强）。
- 权重自动保存至 `./checkpoints/resnet18_cifar10.pt` 与 `./checkpoints/resnet18_cifar100.pt`。
- 实测 ID 测试集分类准确率：**CIFAR-10 为 93.99%**，**CIFAR-100 为 75.54%**。

### 步骤 3：运行全部 OOD 对比、消融与敏感性实验
```powershell
uv run python evaluate.py
```
- 自动冻结骨干模型，完成：
  1. **主对比实验**：8 种方法（MSP、MaxLogit、Energy、ReAct、ASH-S、KNN、ViM、CAR-PRF）在 CIFAR-10 / CIFAR-100 各 4 组 OOD 基准上的 AUROC、FPR95、AUPR 与 10,000 样本打分延迟；
  2. **消融实验**：7 组模块组合（CARE / NPCS / PSOR）定量对比；
  3. **超参数敏感性分析**：通道截断分位数 $p$、主子空间维度占比 $r$ 及融合权重 $\lambda_1, \lambda_2$ 扫描；
  4. **特征可视化数据提取**：ResNet-18 倒数第二层 512 维特征 t-SNE 降维嵌入。
- 完整结果保存至 `./results/eval_results.json` 与 `./results/plot_data.npz`。

### 步骤 4：生成论文高清矢量图表
```powershell
uv run python plot_figures.py
```
- 在 `../paper/figures/` 下自动生成 5 张矢量 PDF 图表：
  - `fig_ablation.pdf`（消融对比柱状图）
  - `fig_sensitivity.pdf`（超参数敏感性曲线）
  - `fig_score_dist.pdf`（ID / OOD 得分概率密度分布对比）
  - `fig_roc_curves.pdf`（Near-OOD / Far-OOD ROC 曲线对比）
  - `fig_tsne.pdf`（特征空间 t-SNE 二维可视化）

---

## 4. 核心实验结果速览

| 方法 | CIFAR-10 平均 AUROC (%) | CIFAR-100 平均 AUROC (%) | 双基准平均 AUROC (%) | 10k 样本打分耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| MSP | 91.06 | 79.34 | 85.20 | 1.21 / 5.03 |
| MaxLogit | 91.91 | 82.90 | 87.41 | 0.26 / 0.42 |
| Energy | 92.01 | 83.06 | 87.54 | 1.70 / 8.91 |
| ReAct | 89.59 | 82.60 | 86.10 | 13.36 / 18.86 |
| ASH-S | 86.42 | 84.51 | 85.47 | 82.81 / 93.30 |
| KNN | 93.13 | 85.66 | 89.40 | 868.56 / 865.80 |
| ViM | **93.85** | 82.58 | 88.22 | 22.56 / 23.52 |
| **CAR-PRF（本文）** | 93.19 | **85.75** | **89.47** | **50.72 / 52.95** |


