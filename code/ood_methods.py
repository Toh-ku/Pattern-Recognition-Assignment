import numpy as np
from scipy.special import logsumexp, softmax
from sklearn.decomposition import PCA


class BaseOODDetector:
    """Base class for post-hoc OOD detectors. Higher score => more likely In-Distribution (ID)."""

    def fit(self, train_feats, train_logits, train_labels, W, b):
        return self

    def score(self, feats, logits, W, b):
        raise NotImplementedError


class MSPDetector(BaseOODDetector):
    """Maximum Softmax Probability (Hendrycks & Gimpel, ICLR 2017)."""

    def score(self, feats, logits, W, b):
        probs = softmax(logits, axis=1)
        return np.max(probs, axis=1)


class MaxLogitDetector(BaseOODDetector):
    """MaxLogit (Hendrycks et al., ICML 2022)."""

    def score(self, feats, logits, W, b):
        return np.max(logits, axis=1)


class EnergyDetector(BaseOODDetector):
    """Energy-based OOD Detection (Liu et al., NeurIPS 2020)."""

    def __init__(self, temperature=1.0):
        self.T = temperature

    def score(self, feats, logits, W, b):
        return self.T * logsumexp(logits / self.T, axis=1)


class ReActDetector(BaseOODDetector):
    """ReAct: Rectified Activations (Sun et al., NeurIPS 2021)."""

    def __init__(self, percentile=90.0):
        self.percentile = percentile
        self.threshold = None

    def fit(self, train_feats, train_logits, train_labels, W, b):
        self.threshold = float(np.percentile(train_feats, self.percentile))
        return self

    def score(self, feats, logits, W, b):
        clipped = np.clip(feats, a_min=None, a_max=self.threshold)
        rect_logits = clipped @ W.T + b
        return logsumexp(rect_logits, axis=1)


class ASHDetector(BaseOODDetector):
    """ASH-S: Extremely Simple Activation Shaping (Djurisic et al., ICLR 2023)."""

    def __init__(self, percentile=65.0):
        self.percentile = percentile

    def score(self, feats, logits, W, b):
        s1 = np.sum(feats, axis=1, keepdims=True)
        thresh = np.percentile(feats, self.percentile, axis=1, keepdims=True)
        pruned = np.where(feats >= thresh, feats, 0.0)
        s2 = np.sum(pruned, axis=1, keepdims=True)
        scale = np.exp(np.clip(s1 / (s2 + 1e-8), a_min=0.0, a_max=5.0))
        shaped = pruned * scale
        shaped_logits = shaped @ W.T + b
        return logsumexp(shaped_logits, axis=1)


class KNNDetector(BaseOODDetector):
    """Deep Nearest Neighbors OOD Detection (Sun et al., ICML 2022)."""

    def __init__(self, k=50, max_bank=10000, seed=42):
        self.k = k
        self.max_bank = max_bank
        self.seed = seed
        self.bank = None

    def _l2_norm(self, x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    def fit(self, train_feats, train_logits, train_labels, W, b):
        normed = self._l2_norm(train_feats)
        if len(normed) > self.max_bank:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(len(normed), size=self.max_bank, replace=False)
            normed = normed[idx]
        self.bank = normed.astype(np.float32)
        return self

    def score(self, feats, logits, W, b):
        normed = self._l2_norm(feats).astype(np.float32)
        scores = np.empty(len(normed), dtype=np.float32)
        chunk = 512
        for i in range(0, len(normed), chunk):
            q = normed[i : i + chunk]
            # Squared Euclidean distance on unit sphere: 2 - 2 * dot
            sim = q @ self.bank.T
            dist_sq = np.maximum(2.0 - 2.0 * sim, 0.0)
            kth = np.partition(dist_sq, self.k, axis=1)[:, self.k]
            scores[i : i + chunk] = -np.sqrt(kth)
        return scores


class ViMDetector(BaseOODDetector):
    """ViM: Virtual-logit Matching (Wang et al., CVPR 2022)."""

    def __init__(self, subspace_ratio=0.5):
        self.subspace_ratio = subspace_ratio
        self.u = None
        self.NS = None
        self.alpha = None

    def fit(self, train_feats, train_logits, train_labels, W, b):
        # Origin u = -W^+ b
        self.u = -np.linalg.pinv(W) @ b
        centered = train_feats - self.u
        dim = train_feats.shape[1]
        n_principal = max(1, int(dim * self.subspace_ratio))
        cov = (centered.T @ centered) / len(centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]
        self.NS = eigvecs[:, n_principal:]  # Null/residual subspace basis

        vlogit_train = np.linalg.norm(centered @ self.NS, axis=1)
        self.alpha = float(np.mean(np.max(train_logits, axis=1)) / (np.mean(vlogit_train) + 1e-8))
        return self

    def score(self, feats, logits, W, b):
        centered = feats - self.u
        vlogit = self.alpha * np.linalg.norm(centered @ self.NS, axis=1)
        energy = logsumexp(logits, axis=1)
        return energy - vlogit


class CARPRFDetector(BaseOODDetector):
    """
    Proposed Method: CAR-PRF
    Channel-wise Adaptive Rectification and Dual-Space Prototype-Residual Fusion
    (通道自适应整流与双空间原型残差融合)
    """

    def __init__(
        self,
        clip_percentile=95.0,
        subspace_ratio=0.5,
        lambda_proto=0.5,
        lambda_res=0.5,
        use_care=True,
        use_proto=True,
        use_res=True,
    ):
        self.clip_percentile = clip_percentile
        self.subspace_ratio = subspace_ratio
        self.lambda_proto = lambda_proto
        self.lambda_res = lambda_res
        self.use_care = use_care
        self.use_proto = use_proto
        self.use_res = use_res

        self.channel_caps = None
        self.prototypes = None
        self.mean_feat = None
        self.NS = None
        self.stats = {}

    @staticmethod
    def _l2_norm(x):
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    def _compute_raw_components(self, feats, logits, W, b):
        # 1. Channel-wise Adaptive Rectified Energy (CARE)
        if self.use_care:
            rect_feats = np.minimum(feats, self.channel_caps)
            rect_logits = rect_feats @ W.T + b
            s_care = logsumexp(rect_logits, axis=1)
        else:
            s_care = logsumexp(logits, axis=1)

        # 2. Normalized Class-Prototype Cosine Similarity (NPCS)
        normed = self._l2_norm(feats)
        cos_sim = normed @ self.prototypes.T
        s_proto = np.max(cos_sim, axis=1)

        # 3. Principal Subspace Orthogonal Residual (PSOR)
        centered = feats - self.mean_feat
        res_norm = np.linalg.norm(centered @ self.NS, axis=1)
        s_res = -res_norm

        return s_care, s_proto, s_res

    def fit(self, train_feats, train_logits, train_labels, W, b):
        # 1. Channel-wise upper quantiles
        self.channel_caps = np.percentile(train_feats, self.clip_percentile, axis=0)

        # 2. L2-normalized class prototypes
        num_classes = int(np.max(train_labels)) + 1
        normed = self._l2_norm(train_feats)
        protos = np.zeros((num_classes, train_feats.shape[1]), dtype=np.float32)
        for c in range(num_classes):
            mask = train_labels == c
            mean_c = np.mean(normed[mask], axis=0)
            protos[c] = mean_c / (np.linalg.norm(mean_c) + 1e-8)
        self.prototypes = protos

        # 3. Principal subspace & orthogonal complement basis via PCA
        self.mean_feat = np.mean(train_feats, axis=0)
        centered = train_feats - self.mean_feat
        dim = train_feats.shape[1]
        n_principal = max(1, int(dim * self.subspace_ratio))
        cov = (centered.T @ centered) / len(centered)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        eigvecs = eigvecs[:, order]
        self.NS = eigvecs[:, n_principal:]

        # 4. Robust ID-only calibration statistics (median & IQR)
        s_care, s_proto, s_res = self._compute_raw_components(train_feats, train_logits, W, b)
        for name, arr in [("care", s_care), ("proto", s_proto), ("res", s_res)]:
            med = float(np.median(arr))
            q75, q25 = np.percentile(arr, [75.0, 25.0])
            iqr = float(max(q75 - q25, 1e-6))
            self.stats[name] = (med, iqr)
        return self

    def score(self, feats, logits, W, b):
        s_care, s_proto, s_res = self._compute_raw_components(feats, logits, W, b)

        z_care = (s_care - self.stats["care"][0]) / self.stats["care"][1]
        z_proto = (s_proto - self.stats["proto"][0]) / self.stats["proto"][1]
        z_res = (s_res - self.stats["res"][0]) / self.stats["res"][1]

        total = z_care.copy()
        if self.use_proto:
            total = total + self.lambda_proto * z_proto
        if self.use_res:
            total = total + self.lambda_res * z_res
        return total
