import os
import json
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from models import resnet18_cifar


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_cifar_tensors(dataset_name, data_dir, device):
    if dataset_name == "cifar10":
        mean, std, num_classes = CIFAR10_MEAN, CIFAR10_STD, 10
        ds_cls = torchvision.datasets.CIFAR10
    elif dataset_name == "cifar100":
        mean, std, num_classes = CIFAR100_MEAN, CIFAR100_STD, 100
        ds_cls = torchvision.datasets.CIFAR100
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    tr_ds = ds_cls(root=data_dir, train=True, download=False)
    te_ds = ds_cls(root=data_dir, train=False, download=False)

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    x_tr = torch.from_numpy(tr_ds.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    x_tr = (x_tr - mean_t) / std_t
    y_tr = torch.tensor(tr_ds.targets, device=device, dtype=torch.long)

    x_te = torch.from_numpy(te_ds.data).permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255.0
    x_te = (x_te - mean_t) / std_t
    y_te = torch.tensor(te_ds.targets, device=device, dtype=torch.long)

    return x_tr, y_tr, x_te, y_te, num_classes


def gpu_augment(x):
    """Ultra-fast GPU RandomCrop(32, padding=4) + RandomHorizontalFlip."""
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    dy = random.randint(0, 8)
    dx = random.randint(0, 8)
    cropped = padded[:, :, dy : dy + 32, dx : dx + 32]
    if random.random() < 0.5:
        cropped = torch.flip(cropped, dims=[3])
    return cropped


@torch.no_grad()
def evaluate_accuracy(model, x_te, y_te, batch_size=256):
    model.eval()
    correct = 0
    for i in range(0, len(x_te), batch_size):
        logits = model(x_te[i : i + batch_size])
        correct += (logits.argmax(dim=1) == y_te[i : i + batch_size]).sum().item()
    return 100.0 * correct / len(x_te)


def train_one_dataset(dataset_name, data_dir, ckpt_dir, epochs=60, lr=0.1, batch_size=256, seed=42):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{dataset_name}] Using device: {device} (GPU-resident fast training)", flush=True)

    x_tr, y_tr, x_te, y_te, num_classes = load_cifar_tensors(dataset_name, data_dir, device)
    model = resnet18_cifar(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_acc = 0.0
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"resnet18_{dataset_name}.pt")

    N = len(x_tr)
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=device)
        running_loss = 0.0
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = gpu_augment(x_tr[idx])
            yb = y_tr[idx]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * len(yb)
        scheduler.step()

        if epoch % 10 == 0 or epoch == epochs:
            acc = evaluate_accuracy(model, x_te, y_te)
            avg_loss = running_loss / N
            elapsed = time.time() - t0
            print(f"[{dataset_name}] Epoch {epoch:02d}/{epochs} | Loss: {avg_loss:.4f} | Test Acc: {acc:.2f}% | Time: {elapsed:.1f}s")
            if acc >= best_acc:
                best_acc = acc
                torch.save({
                    "model_state": model.state_dict(),
                    "dataset": dataset_name,
                    "num_classes": num_classes,
                    "best_acc": best_acc,
                    "epochs": epochs,
                }, ckpt_path)

    print(f"[{dataset_name}] Training complete. Best Test Acc: {best_acc:.2f}% -> {ckpt_path}")
    return best_acc


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--data_dir", type=str, default="./data")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints")
    args = parser.parse_args()

    summary = {}
    for ds in args.datasets:
        summary[ds] = train_one_dataset(ds, args.data_dir, args.ckpt_dir, epochs=args.epochs, batch_size=args.batch_size)

    os.makedirs("./results", exist_ok=True)
    with open("./results/train_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
