# CAR-PRF：基于通道自适应激活整流与双空间原型残差融合的免训练分布外检测

> 研究生《模式识别》课程学术研究论文与完整实验复现代码库  
> **Post-hoc Out-of-Distribution Detection via Channel-wise Adaptive Rectification and Dual-Space Prototype-Residual Fusion (CAR-PRF)**

本项目包含面向深度视觉分类器的免训练（Post-hoc）分布外检测方法 **CAR-PRF** 的完整 PyTorch 复现代码、评测基准、矢量图表生成脚本，以及基于 IEEE Journal 模板排版的课程研究论文源码与 PDF 文档。

---

## 1. 方法简介

深度神经网络在开放环境中常对分布外（Out-of-Distribution, OOD）样本产生高置信度误判。现有免训练方法大多局限于单一空间：输出空间方法易受异常高激活干扰且忽略高维特征流形结构，而特征空间方法在类别数增加时往往受限于协方差估计误差或近邻检索开销。

**CAR-PRF** 在保持预训练骨干网络冻结、且全程仅使用分布内（ID）训练集统计量（无需重训练、无需外部 OOD 数据）的前提下，并行构建三个互补分支并执行无量纲融合：

1. **通道自适应激活整流能量（CARE）**：按 ID 训练集各特征通道的 $p$ 分位数设定通道专属截断上界 $\boldsymbol{\tau} \in \mathbb{R}^D$，抑制 OOD 样本的局部异常脉冲激活，同时保留 ID 正常响应，进而计算整流后的能量得分。
2. **归一化类原型余弦一致性（NPCS）**：在 $L_2$ 归一化超球面上计算测试特征与各类原型的最大余弦相似度，增强语义相近的 **Near-OOD** 区分能力。
3. **主子空间正交残差（PSOR）**：将去中心化后的测试特征投影至 ID 主子空间的正交补空间，以负残差范数刻画流形偏离度，有效检出 **Far-OOD** 样本。
4. **纯 ID 统计鲁棒融合（Median-IQR）**：利用 ID 训练集各分支得分的中位数与四分位距完成无量纲标准化，按默认等权（$\lambda_1 = \lambda_2 = 0.5$）融合输出最终得分：
   $$S_{\text{CAR-PRF}}(\mathbf{x}) = \hat{S}_{\text{CARE}}(\mathbf{x}) + \lambda_1 \hat{S}_{\text{proto}}(\mathbf{x}) + \lambda_2 \hat{S}_{\text{res}}(\mathbf{x})$$

- **统一默认超参数**：$p = 95\%$，$r = 0.5$，$\lambda_1 = 0.5$，$\lambda_2 = 0.5$（跨基准统一，无需针对 OOD 数据集调优）。
- **在线推理复杂度**：单样本后处理复杂度为 $\mathcal{O}(D^2)$，与训练样本量 $N$ 无关，无需常驻保存大规模特征库。

---

## 2. 仓库目录结构

```text
.
├── README.md                      # 项目总览与复现文档（本文件）
├── .gitignore                     # Git 忽略规则（忽略数据集、权重与 LaTeX 临时文件）
├── 课程论文要求与提交说明QZ.pdf       # 课程论文格式与提交规范说明
├── code/                          # 实验代码与评测框架（详见 code/README.md）
│   ├── README.md                  # 代码目录详细说明
│   ├── pyproject.toml             # uv 依赖与 PyTorch CUDA 12.4 索引配置
│   ├── uv.lock                    # 锁定依赖版本
│   ├── download_datasets.py       # 基准数据集下载脚本（CIFAR-10/100 使用国内镜像源）
│   ├── models.py                  # 标准 CIFAR ResNet-18 骨干网络（支持倒数第二层特征提取）
│   ├── train_backbone.py          # GPU 加速训练脚本（AMP + 余弦退火）
│   ├── ood_methods.py             # 7 种对比基线与 CAR-PRF 算法实现
│   ├── evaluate.py                # 主对比、7 组消融、超参敏感性与 t-SNE 评测脚本
│   ├── plot_figures.py            # 自动生成全部 5 张高清矢量 PDF 图表至 paper/figures/
│   ├── checkpoints/               # 训练保存的骨干模型权重（本地生成，不入库）
│   ├── data/                      # 基准数据集缓存目录（本地生成，不入库）
│   └── results/                   # 评测输出（train_summary.json, eval_results.json, plot_data.npz）
└── paper/                         # 课程学术论文（IEEE Journal LaTeX 源码与成品）
    ├── main.tex                   # 中文论文主源码（XeLaTeX + ctex + IEEEtran）
    ├── references.bib             # BibTeX 参考文献库
    ├── compile.ps1                # Windows PowerShell 一键编译脚本
    ├── main.pdf                   # 编译生成的中文论文 PDF
    ├── main_en.pdf                # 英文版论文 PDF
    └── figures/                   # 论文矢量插图（由 code/plot_figures.py 自动生成）
        ├── fig_ablation.pdf       # 模块消融对比柱状图
        ├── fig_sensitivity.pdf    # 超参数敏感性分析曲线
        ├── fig_score_dist.pdf     # ID / OOD 得分概率密度分布对比
        ├── fig_roc_curves.pdf     # Near-OOD / Far-OOD ROC 曲线对比
        └── fig_tsne.pdf           # ResNet-18 倒数第二层特征 t-SNE 二维可视化
```

---

## 3. 环境配置

### 3.1 实验代码环境

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理 Python 虚拟环境与依赖（要求 Python `>=3.10, <3.13`，推荐使用配备 CUDA 12.4 的 NVIDIA GPU）：

```powershell
cd code
uv sync
```

> **参考硬件与软件环境**：单张 NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)，PyTorch 2.6.0+cu124，scikit-learn，scipy，matplotlib。

### 3.2 论文编译环境

如需重新编译 `paper/main.tex`，需安装完整的 TeX 发行版（如 TeX Live 或 MiKTeX），确保包含 `XeLaTeX`、`BibTeX`、`ctex` 与 `IEEEtran` 宏包。

---

## 4. 完整复现流程

### 4.1 复现实验与生成图表

在 `code/` 目录下按顺序执行以下 4 步：

```powershell
cd code

# 步骤 1：下载基准数据集（CIFAR-10 / CIFAR-100 / SVHN / FashionMNIST / KMNIST）
uv run python download_datasets.py

# 步骤 2：训练 CIFAR-10 与 CIFAR-100 的 ResNet-18 骨干网络（60 epochs，batch_size=256）
uv run python train_backbone.py --epochs 60 --batch_size 256

# 步骤 3：运行主对比实验、7 组消融实验、超参敏感性扫描与 t-SNE 特征提取
uv run python evaluate.py

# 步骤 4：根据评测结果绘制 5 张高清矢量 PDF 图表至 ../paper/figures/
uv run python plot_figures.py
```

- **数据集说明**：CIFAR-10 与 CIFAR-100 默认通过国内镜像源高速下载；评测协议涵盖 Near-OOD（CIFAR-10 与 CIFAR-100 互为 OOD）与 Far-OOD（SVHN、FashionMNIST、KMNIST，各 10,000 张）。
- **骨干分类精度**：ResNet-18 冻结前在 ID 测试集上的准确率约为 **CIFAR-10: 93.99%**、**CIFAR-100: 75.5% 左右**。
- **评测输出**：所有定量指标与绘图数据将保存至 `code/results/eval_results.json` 与 `code/results/plot_data.npz`。

### 4.2 编译论文 PDF

在 `paper/` 目录下运行一键编译脚本（Windows PowerShell）：

```powershell
cd paper
.\compile.ps1
```

该脚本将依次执行 `xelatex -> bibtex -> xelatex -> xelatex` 并输出 `paper/main.pdf`。

---

## 5. 核心实验结果速览

### 5.1 双基准主对比与推理延迟

在 CIFAR-10 与 CIFAR-100 共 8 组 OOD 测试任务（每组 1 个 Near-OOD + 3 个 Far-OOD）上的平均检测指标及 10,000 张样本后处理打分耗时如下：

| 方法 | CIFAR-10 平均 AUROC (%) | CIFAR-100 平均 AUROC (%) | 双基准平均 AUROC (%) $\uparrow$ | 双基准平均 FPR95 (%) $\downarrow$ | 双基准平均 AUPR (%) $\uparrow$ | 10k 样本耗时 C10 / C100 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| MSP | 91.06 | 79.34 | 85.20 | 65.38 | 87.07 | 1.21 / 5.03 |
| MaxLogit | 91.91 | 82.90 | 87.41 | 55.80 | 88.44 | 0.26 / 0.42 |
| Energy | 92.01 | 83.06 | 87.54 | 54.96 | 88.55 | 1.70 / 8.91 |
| ReAct | 89.59 | 82.60 | 86.10 | 57.10 | 87.06 | 13.36 / 18.86 |
| ASH-S | 86.42 | 84.51 | 85.47 | 57.92 | 85.74 | 82.81 / 93.30 |
| KNN | 93.13 | 85.66 | 89.40 | **47.69** | 89.90 | 868.56 / 865.80 |
| ViM | **93.85** | 82.58 | 88.22 | 52.85 | 89.70 | 22.56 / 23.52 |
| **CAR-PRF（本文）** | 93.19 | **85.75** | **89.47** | 49.19 | **90.36** | **50.72 / 52.95** |

- **跨基准综合最优**：CAR-PRF 取得全部方法中最高的双基准平均 AUROC（**89.47%**）与平均 AUPR（**90.36%**），并在类别数更多的 CIFAR-100 基准上以 **85.75%** 平均 AUROC 位居第一（较 ViM 提升 3.17%，FPR95 降低 12.28%）。
- **高推理效率**：单卡处理 10,000 个样本仅需约 **51–53 ms**（约 0.005 ms/样本），速度达到 KNN 的 **16.4–17.1 倍**。

### 5.2 模块消融实验摘要

| 消融变体 | CIFAR-10 AUROC / FPR95 / AUPR (%) | CIFAR-100 AUROC / FPR95 / AUPR (%) |
| :--- | :---: | :---: |
| Energy（基础基线） | 92.01 / 36.22 / 91.67 | 83.06 / 73.69 / 85.43 |
| 仅 CARE | 92.19 / 36.08 / 91.81 | 84.06 / 71.95 / 86.20 |
| Energy + NPCS | 92.60 / 40.75 / 93.05 | 84.99 / 65.10 / 86.67 |
| Energy + PSOR | **94.01 / 30.06 / 94.19** | 85.52 / 63.52 / **87.24** |
| CARE + NPCS | 92.60 / 40.73 / 92.95 | 85.41 / 64.43 / 87.03 |
| CARE + PSOR | 93.80 / 31.27 / 93.91 | 85.64 / 61.74 / 87.06 |
| **完整 CAR-PRF** | 93.19 / 37.28 / 93.75 | **85.75 / 61.10** / 86.97 |

---

## 6. 论文插图说明

运行 `code/plot_figures.py` 后，将在 `paper/figures/` 下生成以下 5 张高清矢量 PDF 图表：

- `fig_ablation.pdf`：CIFAR-10 与 CIFAR-100 上逐步叠加 CARE、NPCS 与 PSOR 模块的消融对比柱状图。
- `fig_sensitivity.pdf`：通道截断分位数 $p$、主子空间维度占比 $r$ 及融合权重 $\lambda_2$ 的超参数敏感性曲线。
- `fig_score_dist.pdf`：ID（CIFAR-10）与 Near/Far-OOD（CIFAR-100 / SVHN）在 MSP、Energy、ViM 与 CAR-PRF 下的得分概率密度直方图。
- `fig_roc_curves.pdf`：CIFAR-10 作为 ID 时各方法在 Near-OOD 与 Far-OOD 上的 ROC 曲线对比。
- `fig_tsne.pdf`：ResNet-18 倒数第二层 512 维特征的 t-SNE 二维流形分布可视化。
