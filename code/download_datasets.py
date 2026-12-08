import os
import tarfile
import urllib.request
import torchvision

data_dir = "./data"
os.makedirs(data_dir, exist_ok=True)


def download_file(url, dest_path, label=""):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1024 * 1024:
        print(f"[SKIP] {label} already exists: {dest_path}")
        return True
    print(f"[GET ] {label} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest_path, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0 and done % (1024 * 1024 * 20) < 1024 * 256:
                print(f"  ... {done / 1e6:.1f} / {total / 1e6:.1f} MB ({100 * done / total:.0f}%)")
    print(f"[DONE] {label} ({os.path.getsize(dest_path) / 1e6:.1f} MB)")
    return True


def extract_tar(tar_path, target_dir, check_subdir):
    if os.path.exists(os.path.join(target_dir, check_subdir)):
        print(f"[SKIP] Already extracted: {check_subdir}")
        return
    print(f"[EXT ] Extracting {tar_path} ...")
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(path=target_dir)
    print(f"[DONE] Extracted {check_subdir}")


# 1. CIFAR-10 via Baidu PaddlePaddle China CDN
c10_tar = os.path.join(data_dir, "cifar-10-python.tar.gz")
if os.path.exists(c10_tar) and os.path.getsize(c10_tar) < 160_000_000:
    os.remove(c10_tar)
download_file("https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz", c10_tar, "CIFAR-10")
extract_tar(c10_tar, data_dir, "cifar-10-batches-py")

# 2. CIFAR-100 via Baidu PaddlePaddle China CDN
c100_tar = os.path.join(data_dir, "cifar-100-python.tar.gz")
if os.path.exists(c100_tar) and os.path.getsize(c100_tar) < 160_000_000:
    os.remove(c100_tar)
download_file("https://dataset.bj.bcebos.com/cifar/cifar-100-python.tar.gz", c100_tar, "CIFAR-100")
extract_tar(c100_tar, data_dir, "cifar-100-python")

# 3. SVHN test split (61MB)
print("\nDownloading SVHN (test)...")
try:
    torchvision.datasets.SVHN(root=data_dir, split="test", download=True)
    print("[DONE] SVHN ready.")
except Exception as e:
    print(f"[WARN] SVHN download error: {e}")

# 4. FashionMNIST test split (4MB)
print("\nDownloading FashionMNIST (test)...")
try:
    torchvision.datasets.FashionMNIST(root=data_dir, train=False, download=True)
    print("[DONE] FashionMNIST ready.")
except Exception as e:
    print(f"[WARN] FashionMNIST download error: {e}")

# 5. KMNIST test split (4MB) - fast backup / additional Far-OOD benchmark
print("\nDownloading KMNIST (test)...")
try:
    torchvision.datasets.KMNIST(root=data_dir, train=False, download=True)
    print("[DONE] KMNIST ready.")
except Exception as e:
    print(f"[WARN] KMNIST download error: {e}")

# 6. DTD (Textures) test split
print("\nDownloading DTD (test)...")
try:
    torchvision.datasets.DTD(root=data_dir, split="test", download=True)
    print("[DONE] DTD ready.")
except Exception as e:
    print(f"[WARN] DTD download error: {e}")

print("\nDataset download script finished.")
