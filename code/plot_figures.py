import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# Configure clean Chinese + English font rendering for IEEE figures
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42
plt.rcParams["axes.linewidth"] = 0.8


def plot_score_distributions(data, out_dir):
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.6), dpi=300)
    methods = ["MSP", "Energy", "ViM", "CAR-PRF (Ours)"]
    titles = ["(a) MSP", "(b) Energy", "(c) ViM", "(d) CAR-PRF (本文方法)"]
    oods = [("SVHN", "Far-OOD: SVHN"), ("CIFAR-100", "Near-OOD: CIFAR-100")]

    for row, (ood_key, ood_label) in enumerate(oods):
        for col, (m_key, m_title) in enumerate(zip(methods, titles)):
            ax = axes[row, col]
            s_id = data[f"{m_key}_ID"]
            s_ood = data[f"{m_key}_{ood_key}"]

            # Clip extreme 1% tails only for visual clarity
            lo = np.percentile(np.concatenate([s_id, s_ood]), 1)
            hi = np.percentile(np.concatenate([s_id, s_ood]), 99)
            bins = np.linspace(lo, hi, 40)

            ax.hist(s_id, bins=bins, density=True, alpha=0.58, color="#1f77b4", label="ID (CIFAR-10)")
            ax.hist(s_ood, bins=bins, density=True, alpha=0.58, color="#d62728", label=ood_key)
            if row == 0:
                ax.set_title(m_title, fontsize=10, fontweight="bold")
            if col == 0:
                ax.set_ylabel(f"{ood_label}\n概率密度", fontsize=8.5)
            ax.tick_params(labelsize=7.5)
            ax.grid(True, linestyle="--", alpha=0.3)
            if row == 0 and col == 3:
                ax.legend(fontsize=7.5, loc="upper left", frameon=True)
            elif row == 1 and col == 3:
                ax.legend(fontsize=7.5, loc="upper left", frameon=True)

    plt.tight_layout(pad=1.0)
    out_path = os.path.join(out_dir, "fig_score_dist.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_roc_curves(data, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), dpi=300)
    methods = [
        ("MSP", "#7f7f7f", "--"),
        ("Energy", "#ff7f0e", "-."),
        ("KNN", "#2ca02c", ":"),
        ("ViM", "#9467bd", "--"),
        ("CAR-PRF (Ours)", "#d62728", "-"),
    ]
    panels = [
        ("CIFAR-100", "(a) Near-OOD: CIFAR-10 vs. CIFAR-100"),
        ("SVHN", "(b) Far-OOD: CIFAR-10 vs. SVHN"),
    ]

    for ax, (ood_key, title) in zip(axes, panels):
        for m_key, color, ls in methods:
            s_id = data[f"{m_key}_ID"]
            s_ood = data[f"{m_key}_{ood_key}"]
            y_true = np.concatenate([np.ones(len(s_id)), np.zeros(len(s_ood))])
            y_score = np.concatenate([s_id, s_ood])
            fpr, tpr, _ = roc_curve(y_true, y_score)
            auc_val = roc_auc_score(y_true, y_score) * 100.0
            lw = 2.0 if "Ours" in m_key else 1.2
            label = f"{'CAR-PRF (本文)' if 'Ours' in m_key else m_key} ({auc_val:.2f}%)"
            ax.plot(fpr, tpr, color=color, linestyle=ls, linewidth=lw, label=label)

        ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.7, alpha=0.5)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("假阳性率 (FPR)", fontsize=8.5)
        ax.set_ylabel("真阳性率 (TPR)", fontsize=8.5)
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.02])
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(fontsize=7.3, loc="lower right", frameon=True)
        ax.tick_params(labelsize=8)

    plt.tight_layout(pad=1.0)
    out_path = os.path.join(out_dir, "fig_roc_curves.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_ablation(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), dpi=300)
    order = ["Energy (Base)", "CARE only", "CARE + NPCS", "CARE + PSOR", "Full CAR-PRF"]
    short_labels = ["Energy\n(基线)", "+CARE", "+CARE\n+NPCS", "+CARE\n+PSOR", "CAR-PRF\n(完整)"]
    x = np.arange(len(order))
    width = 0.35

    for idx, (ds, title) in enumerate([("cifar10", "(a) ID: CIFAR-10 平均指标"), ("cifar100", "(b) ID: CIFAR-100 平均指标")]):
        ax1 = axes[idx]
        ab = results[ds]["ablation"]
        aurocs = [ab[k]["avg_auroc"] for k in order]
        fprs = [ab[k]["avg_fpr95"] for k in order]

        b1 = ax1.bar(x - width / 2, aurocs, width, color="#1f77b4", alpha=0.85, label="AUROC (↑)")
        ax1.set_ylabel("AUROC (%)", color="#1f77b4", fontsize=8.5)
        ax1.set_ylim(min(aurocs) - 4.0, min(100.0, max(aurocs) + 3.0))
        ax1.set_xticks(x)
        ax1.set_xticklabels(short_labels, fontsize=7.5)
        ax1.set_title(title, fontsize=9.5, fontweight="bold")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.3)

        ax2 = ax1.twinx()
        b2 = ax2.bar(x + width / 2, fprs, width, color="#d62728", alpha=0.80, label="FPR95 (↓)")
        ax2.set_ylabel("FPR95 (%)", color="#d62728", fontsize=8.5)
        ax2.set_ylim(max(0.0, min(fprs) - 6.0), max(fprs) + 8.0)

        for rect, val in zip(b1, aurocs):
            ax1.text(rect.get_x() + rect.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, color="#1f77b4")
        for rect, val in zip(b2, fprs):
            ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.5, f"{val:.1f}", ha="center", va="bottom", fontsize=6.5, color="#d62728")

        if idx == 0:
            lines1, labels1 = ax1.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.2, frameon=True)

    plt.tight_layout(pad=1.0)
    out_path = os.path.join(out_dir, "fig_ablation.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_sensitivity(results, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), dpi=300)
    configs = [
        ("clip_percentile", "通道截断分位数 $p$ (%)", "(a) 整流分位数 $p$ 敏感性"),
        ("subspace_ratio", "主子空间维度占比 $r$", "(b) 子空间比例 $r$ 敏感性"),
        ("lambda_res", "残差融合权重 $\\lambda_2$", "(c) 融合权重 $\\lambda_2$ 敏感性"),
    ]

    for ax, (key, xlabel, title) in zip(axes, configs):
        for ds, label, color, marker in [
            ("cifar10", "CIFAR-10 (ID)", "#1f77b4", "o"),
            ("cifar100", "CIFAR-100 (ID)", "#d62728", "s"),
        ]:
            sens = results[ds]["sensitivity"][key]
            xs = [float(k) for k in sens.keys()]
            ys = [sens[k]["auroc"] for k in sens.keys()]
            ax.plot(xs, ys, marker=marker, color=color, linewidth=1.6, markersize=4.5, label=label)

        ax.set_title(title, fontsize=9.2, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.set_ylabel("平均 AUROC (%)", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.tick_params(labelsize=7.8)
        ax.legend(fontsize=7.5, frameon=True)

    plt.tight_layout(pad=1.0)
    out_path = os.path.join(out_dir, "fig_sensitivity.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def plot_tsne(data, out_dir):
    fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.6), dpi=300)
    emb_id = data["tsne_emb_id"]
    emb_svhn = data["tsne_emb_svhn"]
    emb_c100 = data["tsne_emb_c100"]

    ax.scatter(emb_id[:, 0], emb_id[:, 1], s=7, alpha=0.55, color="#1f77b4", label="ID: CIFAR-10")
    ax.scatter(emb_c100[:, 0], emb_c100[:, 1], s=7, alpha=0.45, color="#ff7f0e", label="Near-OOD: CIFAR-100")
    ax.scatter(emb_svhn[:, 0], emb_svhn[:, 1], s=7, alpha=0.50, color="#d62728", label="Far-OOD: SVHN")

    ax.set_title("ResNet-18 倒数第二层特征 t-SNE 可视化", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("t-SNE 维度 1", fontsize=8.5)
    ax.set_ylabel("t-SNE 维度 2", fontsize=8.5)
    ax.legend(fontsize=7.8, markerscale=1.8, loc="best", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.tick_params(labelsize=7.8)

    plt.tight_layout(pad=0.8)
    out_path = os.path.join(out_dir, "fig_tsne.pdf")
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


if __name__ == "__main__":
    out_dir = os.path.abspath("../paper/figures")
    os.makedirs(out_dir, exist_ok=True)
    with open("./results/eval_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    data = np.load("./results/plot_data.npz")

    plot_score_distributions(data, out_dir)
    plot_roc_curves(data, out_dir)
    plot_ablation(results, out_dir)
    plot_sensitivity(results, out_dir)
    plot_tsne(data, out_dir)
    print("All figures generated successfully.")
