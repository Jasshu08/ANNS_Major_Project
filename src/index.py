"""IVF-PQ indexing only: train codebooks and encode a database into PQ codes.

No query-time search, ADC distance tables, Top-K logic, or FPGA timing model
is included in this module.
"""
from dataclasses import dataclass
from pathlib import Path
import math
import numpy as np


@dataclass
class IVFPQConfig:
    dim: int = 128
    m: int = 32
    k_star: int = 1024
    nlist: int = 1024
    precision: str = "int16"  # "float32" or "int16"
    seed: int = 42
    kmeans_iterations: int = 20
    batch_size: int = 8192

    def __post_init__(self):
        if self.dim <= 0 or self.m <= 0 or self.dim % self.m:
            raise ValueError("dim must be positive and divisible by m")
        if self.k_star <= 0 or self.nlist <= 0:
            raise ValueError("k_star and nlist must be positive")
        if self.precision not in ("float32", "int16"):
            raise ValueError("precision must be 'float32' or 'int16'")
        if self.kmeans_iterations <= 0 or self.batch_size <= 0:
            raise ValueError("kmeans_iterations and batch_size must be positive")

    @property
    def d_sub(self) -> int:
        return self.dim // self.m

    @property
    def pq_code_bits(self) -> int:
        return max(1, math.ceil(math.log2(self.k_star)))


class Quantizer:
    """One global affine quantizer shared by database and training vectors."""
    def __init__(self, precision: str = "int16"):
        self.precision = precision
        self.scale = 1.0
        self.offset = 0.0

    def fit(self, x: np.ndarray) -> None:
        if self.precision == "int16":
            x = np.asarray(x, dtype=np.float32)
            lo, hi = float(np.min(x)), float(np.max(x))
            self.offset = (lo + hi) / 2.0
            half_range = max((hi - lo) / 2.0, 1e-12)
            # Map the observed range approximately to the full signed int16 range.
            self.scale = 32767.0 / half_range

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.precision == "float32":
            return x.astype(np.float32, copy=False)
        q = np.rint((x - self.offset) * self.scale)
        return np.clip(q, -32768, 32767).astype(np.int16)

    def state(self) -> dict:
        return {"scale": float(self.scale), "offset": float(self.offset)}


def _assign_nearest(data: np.ndarray, centroids: np.ndarray, batch_size: int) -> np.ndarray:
    """Nearest-centroid assignment in batches to limit temporary memory."""
    x = np.asarray(data, dtype=np.float32)
    c = np.asarray(centroids, dtype=np.float32)
    c_norm = np.sum(c * c, axis=1)
    labels = np.empty(x.shape[0], dtype=np.int32)
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size]
        d = (np.sum(xb * xb, axis=1, keepdims=True)
             + c_norm[None, :] - 2.0 * (xb @ c.T))
        labels[start:start + len(xb)] = np.argmin(d, axis=1)
    return labels


def _kmeans(data: np.ndarray, k: int, n_iter: int,
            rng: np.random.Generator, batch_size: int) -> np.ndarray:
    """K-means with batched assignment; returns float32 centroids."""
    x = np.asarray(data, dtype=np.float32)
    n, width = x.shape
    if n == 0:
        raise ValueError("Cannot train K-means on an empty array")
    if k > n:
        raise ValueError(f"Need at least k={k} training samples, got {n}")

    centroids = x[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(n_iter):
        labels = _assign_nearest(x, centroids, batch_size)
        sums = np.zeros((k, width), dtype=np.float64)
        counts = np.bincount(labels, minlength=k)
        np.add.at(sums, labels, x)
        nonempty = counts > 0
        centroids[nonempty] = (sums[nonempty] / counts[nonempty, None]).astype(np.float32)
        # Re-seed empty clusters from random training samples.
        empty = np.flatnonzero(~nonempty)
        if empty.size:
            centroids[empty] = x[rng.choice(n, size=empty.size, replace=False)]
    return centroids


class IVFPQIndex:
    """Trains IVF/PQ codebooks and produces the final compressed database."""
    def __init__(self, cfg: IVFPQConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.quantizer = Quantizer(cfg.precision)
        self.ivf_centroids = None       # (nlist, D)
        self.pq_codebook = None         # (M, k_star, d_sub)
        self.ivf_assignments = None     # (N,), original database order
        self.pq_codes = None            # (N, M), original database order
        self.cluster_offsets = None    # (nlist,), into cluster-ordered arrays
        self.cluster_lengths = None    # (nlist,)
        self.flat_ids = None            # (N,), original database IDs
        self.flat_codes = None          # (N, M), cluster-ordered PQ codes

    def build(self, vectors: np.ndarray, train_vectors: np.ndarray | None = None) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.cfg.dim:
            raise ValueError(f"vectors must have shape (N, {self.cfg.dim})")
        if vectors.shape[0] == 0:
            raise ValueError("Database is empty")

        training = vectors if train_vectors is None else np.asarray(train_vectors, dtype=np.float32)
        if training.ndim != 2 or training.shape[1] != self.cfg.dim:
            raise ValueError(f"train_vectors must have shape (N, {self.cfg.dim})")
        if training.shape[0] < max(self.cfg.nlist, self.cfg.k_star):
            raise ValueError("Training set must contain at least max(nlist, k_star) vectors")

        # Quantize first, then train and encode in the same numerical domain.
        self.quantizer.fit(training)
        train_q = self.quantizer.transform(training).astype(np.float32)
        base_q = self.quantizer.transform(vectors).astype(np.float32)

        # 1) IVF: train coarse centroids and assign training/database vectors.
        ivf_centroids = _kmeans(
            train_q, self.cfg.nlist, self.cfg.kmeans_iterations,
            self.rng, self.cfg.batch_size
        )
        self.ivf_centroids = self._store_centroids(ivf_centroids)
        train_ivf_labels = _assign_nearest(train_q, self.ivf_centroids, self.cfg.batch_size)
        train_residuals = train_q - self.ivf_centroids[train_ivf_labels]

        # 2) PQ: independently train one codebook for each subvector position.
        m, ds, ks = self.cfg.m, self.cfg.d_sub, self.cfg.k_star
        codebook = np.empty((m, ks, ds), dtype=np.float32)
        for j in range(m):
            sub = train_residuals[:, j * ds:(j + 1) * ds]
            codebook[j] = _kmeans(
                sub, ks, self.cfg.kmeans_iterations,
                self.rng, self.cfg.batch_size
            )
        self.pq_codebook = self._store_centroids(codebook)

        # 3) Encode every base vector: IVF assignment followed by M PQ indices.
        self.ivf_assignments = _assign_nearest(base_q, self.ivf_centroids, self.cfg.batch_size)
        residuals = base_q - self.ivf_centroids[self.ivf_assignments]
        code_dtype = np.uint8 if ks <= 256 else np.uint16
        self.pq_codes = np.empty((len(vectors), m), dtype=code_dtype)
        for j in range(m):
            sub = residuals[:, j * ds:(j + 1) * ds]
            labels = _assign_nearest(sub, self.pq_codebook[j], self.cfg.batch_size)
            self.pq_codes[:, j] = labels.astype(code_dtype)

        # Also create cluster-contiguous layout matching the paper's external-memory order.
        order = np.argsort(self.ivf_assignments, kind="stable")
        self.flat_ids = order.astype(np.int32)
        self.flat_codes = self.pq_codes[order].copy()
        counts = np.bincount(self.ivf_assignments, minlength=self.cfg.nlist)
        self.cluster_lengths = counts.astype(np.int32)
        self.cluster_offsets = np.zeros(self.cfg.nlist, dtype=np.int64)
        if self.cfg.nlist > 1:
            self.cluster_offsets[1:] = np.cumsum(counts[:-1], dtype=np.int64)

    def _store_centroids(self, centroids: np.ndarray) -> np.ndarray:
        """Store trained centroids in the configured arithmetic precision."""
        if self.cfg.precision == "int16":
            return np.clip(np.rint(centroids), -32768, 32767).astype(np.int16)
        return centroids.astype(np.float32)

    def save(self, path: str | Path, save_codes_npy: bool = True) -> None:
        """Save codebooks, IVF assignments, and quantized PQ dataset."""
        if self.pq_codes is None:
            raise RuntimeError("Build the index before saving")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            dim=np.int32(self.cfg.dim), m=np.int32(self.cfg.m),
            d_sub=np.int32(self.cfg.d_sub), k_star=np.int32(self.cfg.k_star),
            nlist=np.int32(self.cfg.nlist), precision=np.array(self.cfg.precision),
            pq_code_bits=np.int32(self.cfg.pq_code_bits),
            quantizer_scale=np.float64(self.quantizer.scale),
            quantizer_offset=np.float64(self.quantizer.offset),
            ivf_centroids=self.ivf_centroids,
            pq_codebook=self.pq_codebook,
            ivf_assignments=self.ivf_assignments,
            pq_codes=self.pq_codes,
            cluster_offsets=self.cluster_offsets,
            cluster_lengths=self.cluster_lengths,
            flat_ids=self.flat_ids,
            flat_codes=self.flat_codes,
        )
        if save_codes_npy:
            np.save(path.with_name(path.stem + "_pq_codes.npy"), self.pq_codes)

    def summary(self) -> dict:
        if self.pq_codes is None:
            raise RuntimeError("Index has not been built")
        return {
            "database_vectors": int(self.pq_codes.shape[0]),
            "dimension": self.cfg.dim,
            "ivf_clusters": self.cfg.nlist,
            "pq_subvectors": self.cfg.m,
            "pq_centroids_per_subvector": self.cfg.k_star,
            "bits_per_pq_code": self.cfg.pq_code_bits,
            "pq_codes_shape": tuple(self.pq_codes.shape),
            "pq_codes_dtype": str(self.pq_codes.dtype),
            "precision": self.cfg.precision,
        }
