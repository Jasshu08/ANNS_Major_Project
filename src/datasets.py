from pathlib import Path
from typing import Optional, Tuple
import numpy as np


def read_fvecs(path: str | Path, max_rows: Optional[int] = None) -> np.ndarray:
    """Reads a standard .fvecs file into a contiguous (N, D) float32 array."""
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    dim = int(raw[0])
    row_stride = dim + 1
    total_rows = raw.size // row_stride
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)
        raw = raw[: total_rows * row_stride]
    mat = raw.reshape(total_rows, row_stride)
    return mat[:, 1:].view(np.float32).copy()


def read_ivecs(path: str | Path, max_rows: Optional[int] = None) -> np.ndarray:
    """Reads a standard .ivecs file (e.g., ground-truth IDs) into an (N, K) int32 array."""
    raw = np.fromfile(path, dtype=np.int32)
    if raw.size == 0:
        return np.empty((0, 0), dtype=np.int32)
    k = int(raw[0])
    row_stride = k + 1
    total_rows = raw.size // row_stride
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)
        raw = raw[: total_rows * row_stride]
    mat = raw.reshape(total_rows, row_stride)
    return mat[:, 1:].copy()


def load_sift_dataset(
    data_dir: str | Path = "data/sift",
    prefix: str = "sift",
    max_base: Optional[int] = None,
    max_learn: Optional[int] = None,
    max_queries: Optional[int] = None,
    require_learn: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    """Loads base, optional learn, query, and ground-truth arrays from data_dir."""
    root = Path(data_dir)
    base = read_fvecs(root / f"{prefix}_base.fvecs", max_rows=max_base)
    learn_path = root / f"{prefix}_learn.fvecs"
    if learn_path.exists():
        learn = read_fvecs(learn_path, max_rows=max_learn)
    elif require_learn:
        raise FileNotFoundError(f"Required learn file not found: {learn_path}")
    else:
      learn = None
    queries = read_fvecs(root / f"{prefix}_query.fvecs", max_rows=max_queries)
    gt = read_ivecs(root / f"{prefix}_groundtruth.ivecs", max_rows=max_queries)
    return base, learn, queries, gt