import os
import json
import time
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from sklearn.manifold import TSNE

from models import resnet18_cifar
from train_backbone import CIFAR10_MEAN, CIFAR10_STD, CIFAR100_MEAN, CIFAR100_STD
from ood_methods import (
    MSPDetector,
    MaxLogitDetector,
    EnergyDetector,
    ReActDetector,
    ASHDetector,
    KNNDetector,
    ViMDetector,
    CARPRFDetector,
)


def compute_ood_metrics(id_scores, ood_scores):
    """Higher score => ID (label 1), lower score => OOD (label 0)."""
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_scores = np.concatenate([id_scores, ood_scores])
    auroc = roc_auc_score(y_true, y_scores) * 100.0
    aupr = average_precision_score(y_true, y_scores) * 100.0

    # FPR@95%TPR: false positive rate of OOD samples when 95% of ID samples are correctly accepted
    thresh = np.percentile(id_scores, 5.0)
    fpr95 = float(np.mean(ood_scores >= thresh)) * 100.0
    return {"auroc": round(float(auroc), 2), "fpr95": round(float(fpr95), 2), "aupr": round(float(aupr), 2)}


@torch.no_grad()
def extract_features(model, loader, device, max_samples=None):
    model.eval()
    all_feats, all_logits, all_labels = [], [], []
    count = 0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        logits, feats = model.forward_features(x)
        all_feats.append(feats.cpu().numpy())
        all_logits.append(logits.cpu().numpy())
        all_labels.append(y.numpy() if isinstance(y, torch.Tensor) else np.array(y))
        count += len(x)
        if max_samples is not None and count >= max_samples:
            break
    feats = np.concatenate(all_feats, axis=0)
    logits = np.concatenate(all_logits, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    if max_samples is not None:
        feats, logits, labels = feats[:max_samples], logits[:max_samples], labels[:max_samples]
    return feats.astype(np.float32), logits.astype(np.float32), labels


def get_ood_loaders(id_name, data_dir, batch_size=256):
    if id_name == "cifar10":
        mean, std = CIFAR10_MEAN, CIFAR10_STD
        near_name = "CIFAR-100"
        near_cls = torchvision.datasets.CIFAR100
    else:
        mean, std = CIFAR100_MEAN, CIFAR100_STD
        near_name = "CIFAR-10"
        near_cls = torchvision.datasets.CIFAR10

    tf_rgb = T.Compose([
        T.Resize((32, 32)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    tf_gray = T.Compose([
        T.Resize((32, 32)),
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    loaders = {}
    loaders[near_name] = DataLoader(
        near_cls(root=data_dir, train=False, download=False, transform=tf_rgb),
        batch_size=batch_size, shuffle=False, num_workers=0
    )
    loaders["SVHN"] = DataLoader(
        torchvision.datasets.SVHN(root=data_dir, split="test", download=False, transform=tf_rgb),
        batch_size=batch_size, shuffle=False, num_workers=0
    )
    loaders["FashionMNIST"] = DataLoader(
        torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=False, transform=tf_gray),
        batch_size=batch_size, shuffle=False, num_workers=0
    )
    loaders["KMNIST"] = DataLoader(
        torchvision.datasets.KMNIST(root=data_dir, train=False, download=False, transform=tf_gray),
        batch_size=batch_size, shuffle=False, num_workers=0
    )
    return loaders


def evaluate_id_dataset(id_name, data_dir="./data", ckpt_dir="./checkpoints", batch_size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(ckpt_dir, f"resnet18_{id_name}.pt")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    num_classes = ckpt["num_classes"]

    model = resnet18_cifar(num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    W = model.fc.weight.detach().cpu().numpy().astype(np.float32)
    b = model.fc.bias.detach().cpu().numpy().astype(np.float32)

    mean, std = (CIFAR10_MEAN, CIFAR10_STD) if id_name == "cifar10" else (CIFAR100_MEAN, CIFAR100_STD)
    tf_id = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    ds_cls = torchvision.datasets.CIFAR10 if id_name == "cifar10" else torchvision.datasets.CIFAR100

    id_train_loader = DataLoader(ds_cls(root=data_dir, train=True, download=False, transform=tf_id), batch_size=batch_size, shuffle=False, num_workers=0)
    id_test_loader = DataLoader(ds_cls(root=data_dir, train=False, download=False, transform=tf_id), batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"\n=== [{id_name.upper()}] Extracting ID features ===")
    tr_feats, tr_logits, tr_labels = extract_features(model, id_train_loader, device)
    id_feats, id_logits, id_labels = extract_features(model, id_test_loader, device)
    id_acc = float(np.mean(np.argmax(id_logits, axis=1) == id_labels)) * 100.0
    print(f"[{id_name.upper()}] Verified ID Test Accuracy: {id_acc:.2f}%")

    ood_loaders = get_ood_loaders(id_name, data_dir, batch_size=batch_size)
    ood_data = {}
    for ood_name, loader in ood_loaders.items():
        feats, logits, _ = extract_features(model, loader, device, max_samples=10000)
        ood_data[ood_name] = (feats, logits)
        print(f"  OOD [{ood_name}]: {len(feats)} samples extracted")

    # 1. Main comparison across 8 methods
    detectors = {
        "MSP": MSPDetector(),
        "MaxLogit": MaxLogitDetector(),
        "Energy": EnergyDetector(temperature=1.0),
        "ReAct": ReActDetector(percentile=90.0),
        "ASH-S": ASHDetector(percentile=65.0),
        "KNN": KNNDetector(k=50, max_bank=10000),
        "ViM": ViMDetector(subspace_ratio=0.5),
        "CAR-PRF (Ours)": CARPRFDetector(clip_percentile=95.0, subspace_ratio=0.5, lambda_proto=0.5, lambda_res=0.5),
    }

    main_results = {}
    latency_ms = {}
    saved_scores = {}

    for m_name, det in detectors.items():
        det.fit(tr_feats, tr_logits, tr_labels, W, b)
        t0 = time.perf_counter()
        id_scores = det.score(id_feats, id_logits, W, b)
        dt = (time.perf_counter() - t0) * 1000.0
        latency_ms[m_name] = round(dt, 2)

        main_results[m_name] = {}
        aurocs, fprs, auprs = [], [], []
        for ood_name, (of, ol) in ood_data.items():
            ood_scores = det.score(of, ol, W, b)
            metrics = compute_ood_metrics(id_scores, ood_scores)
            main_results[m_name][ood_name] = metrics
            aurocs.append(metrics["auroc"])
            fprs.append(metrics["fpr95"])
            auprs.append(metrics["aupr"])

            if id_name == "cifar10" and m_name in ["MSP", "Energy", "ViM", "KNN", "CAR-PRF (Ours)"]:
                saved_scores[f"{m_name}_ID"] = id_scores
                saved_scores[f"{m_name}_{ood_name}"] = ood_scores

        main_results[m_name]["Average"] = {
            "auroc": round(float(np.mean(aurocs)), 2),
            "fpr95": round(float(np.mean(fprs)), 2),
            "aupr": round(float(np.mean(auprs)), 2),
        }
        avg = main_results[m_name]["Average"]
        print(f"  {m_name:16s} | Avg AUROC: {avg['auroc']:6.2f}% | Avg FPR95: {avg['fpr95']:6.2f}% | Time: {dt:6.1f} ms")

    # 2. Ablation study
    ablation_configs = {
        "Energy (Base)": dict(use_care=False, use_proto=False, use_res=False),
        "CARE only": dict(use_care=True, use_proto=False, use_res=False),
        "Energy + NPCS": dict(use_care=False, use_proto=True, use_res=False),
        "Energy + PSOR": dict(use_care=False, use_proto=False, use_res=True),
        "CARE + NPCS": dict(use_care=True, use_proto=True, use_res=False),
        "CARE + PSOR": dict(use_care=True, use_proto=False, use_res=True),
        "Full CAR-PRF": dict(use_care=True, use_proto=True, use_res=True),
    }
    ablation_results = {}
    for ab_name, cfg in ablation_configs.items():
        det = CARPRFDetector(clip_percentile=95.0, subspace_ratio=0.5, lambda_proto=0.5, lambda_res=0.5, **cfg)
        det.fit(tr_feats, tr_logits, tr_labels, W, b)
        id_s = det.score(id_feats, id_logits, W, b)
        aurocs, fprs = [], []
        per_ood = {}
        for ood_name, (of, ol) in ood_data.items():
            m = compute_ood_metrics(id_s, det.score(of, ol, W, b))
            per_ood[ood_name] = m
            aurocs.append(m["auroc"])
            fprs.append(m["fpr95"])
        ablation_results[ab_name] = {
            "per_ood": per_ood,
            "avg_auroc": round(float(np.mean(aurocs)), 2),
            "avg_fpr95": round(float(np.mean(fprs)), 2),
        }

    # 3. Sensitivity analysis (clip percentile, subspace ratio, lambda_proto, lambda_res)
    sensitivity = {"clip_percentile": {}, "subspace_ratio": {}, "lambda_proto": {}, "lambda_res": {}}
    for p in [80, 85, 90, 95, 98, 99]:
        det = CARPRFDetector(clip_percentile=float(p), subspace_ratio=0.5, lambda_proto=0.5, lambda_res=0.5).fit(tr_feats, tr_logits, tr_labels, W, b)
        id_s = det.score(id_feats, id_logits, W, b)
        aurocs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["auroc"] for of, ol in ood_data.values()]
        fprs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["fpr95"] for of, ol in ood_data.values()]
        sensitivity["clip_percentile"][str(p)] = {"auroc": round(float(np.mean(aurocs)), 2), "fpr95": round(float(np.mean(fprs)), 2)}

    for r in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        det = CARPRFDetector(clip_percentile=95.0, subspace_ratio=r, lambda_proto=0.5, lambda_res=0.5).fit(tr_feats, tr_logits, tr_labels, W, b)
        id_s = det.score(id_feats, id_logits, W, b)
        aurocs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["auroc"] for of, ol in ood_data.values()]
        fprs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["fpr95"] for of, ol in ood_data.values()]
        sensitivity["subspace_ratio"][str(r)] = {"auroc": round(float(np.mean(aurocs)), 2), "fpr95": round(float(np.mean(fprs)), 2)}

    for lp in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
        det = CARPRFDetector(clip_percentile=95.0, subspace_ratio=0.5, lambda_proto=lp, lambda_res=0.5).fit(tr_feats, tr_logits, tr_labels, W, b)
        id_s = det.score(id_feats, id_logits, W, b)
        aurocs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["auroc"] for of, ol in ood_data.values()]
        fprs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["fpr95"] for of, ol in ood_data.values()]
        sensitivity["lambda_proto"][str(lp)] = {"auroc": round(float(np.mean(aurocs)), 2), "fpr95": round(float(np.mean(fprs)), 2)}

    for lr in [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]:
        det = CARPRFDetector(clip_percentile=95.0, subspace_ratio=0.5, lambda_proto=0.5, lambda_res=lr).fit(tr_feats, tr_logits, tr_labels, W, b)
        id_s = det.score(id_feats, id_logits, W, b)
        aurocs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["auroc"] for of, ol in ood_data.values()]
        fprs = [compute_ood_metrics(id_s, det.score(of, ol, W, b))["fpr95"] for of, ol in ood_data.values()]
        sensitivity["lambda_res"][str(lr)] = {"auroc": round(float(np.mean(aurocs)), 2), "fpr95": round(float(np.mean(fprs)), 2)}

    # 4. t-SNE data for CIFAR-10 visualization
    tsne_payload = None
    if id_name == "cifar10":
        rng = np.random.default_rng(42)
        n_sub = 600
        idx_id = rng.choice(len(id_feats), n_sub, replace=False)
        idx_svhn = rng.choice(len(ood_data["SVHN"][0]), n_sub, replace=False)
        idx_c100 = rng.choice(len(ood_data["CIFAR-100"][0]), n_sub, replace=False)
        X_all = np.vstack([id_feats[idx_id], ood_data["SVHN"][0][idx_svhn], ood_data["CIFAR-100"][0][idx_c100]])
        emb = TSNE(n_components=2, random_state=42, perplexity=30, init="pca", learning_rate="auto").fit_transform(X_all)
        tsne_payload = {
            "emb_id": emb[:n_sub],
            "emb_svhn": emb[n_sub : 2 * n_sub],
            "emb_c100": emb[2 * n_sub :],
            "id_labels": id_labels[idx_id],
        }

    return {
        "id_acc": round(id_acc, 2),
        "main_results": main_results,
        "latency_ms": latency_ms,
        "ablation": ablation_results,
        "sensitivity": sensitivity,
    }, saved_scores, tsne_payload


if __name__ == "__main__":
    os.makedirs("./results", exist_ok=True)
    all_out = {}
    plot_npz = {}
    for ds in ["cifar10", "cifar100"]:
        res, scores, tsne_data = evaluate_id_dataset(ds)
        all_out[ds] = res
        if scores:
            plot_npz.update(scores)
        if tsne_data:
            plot_npz.update({f"tsne_{k}": v for k, v in tsne_data.items()})

    with open("./results/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2, ensure_ascii=False)
    np.savez_compressed("./results/plot_data.npz", **plot_npz)
    print("\nSaved evaluation results to ./results/eval_results.json and ./results/plot_data.npz")
