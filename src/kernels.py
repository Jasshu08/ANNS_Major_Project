from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np
from src.index import IVFPQIndex


@dataclass
class KernelMetrics:
    lcm_qpm_cycles: float
    dcm_batches: int
    total_candidates_scored: int
    required_bw_gbps: float
    est_latency_ms: float


def top_k_1_select(distances: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray]:
    """Selects the k smallest distances and their cluster IDs (Top-K I)."""
    k_eff = min(k, distances.shape[0])
    order = np.argsort(distances)[:k_eff]
    return order.astype(np.int32), distances[order]


def dcm_batch_distances(codes_batch: np.ndarray, ids_batch: np.ndarray, dist_table: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Computes approximate L2 distances for a batch of PQ codes via ADC lookup."""
    # codes_batch: (B, M), dist_table: (M, k*)
    m_idx = np.arange(codes_batch.shape[1])[None, :]
    sub_dists = dist_table[m_idx, codes_batch]  # (B, M)
    totals = np.sum(sub_dists, axis=1, dtype=np.int64)
    return ids_batch, totals


class TopK2Accumulator:
    """Two-stage Top-K II candidate sorter/merger (Stage 1 batch sort, Stage 2 merge)."""

    def __init__(self, k: int):
        self.k = k
        self.ids = np.zeros(k, dtype=np.int32)
        self.dists = np.full(k, np.iinfo(np.int64).max, dtype=np.int64)

    def update(self, batch_ids: np.ndarray, batch_dists: np.ndarray) -> None:
        if batch_ids.size == 0:
            return
        # Stage 1: sort incoming batch and keep best min(len, k)
        p3_prime = min(self.k, batch_dists.size)
        stage1_order = np.argsort(batch_dists)[:p3_prime]
        s1_ids = batch_ids[stage1_order]
        s1_dists = batch_dists[stage1_order]

        # Stage 2: merge with running Top-K list
        merged_ids = np.concatenate([self.ids, s1_ids])
        merged_dists = np.concatenate([self.dists, s1_dists])
        keep = np.argsort(merged_dists)[: self.k]
        self.ids = merged_ids[keep]
        self.dists = merged_dists[keep]


def estimate_hardware_metrics(
    index: IVFPQIndex,
    p3: int = 16,
    fmax_mhz: float = 250.0,
    n_vectors: int = None,
) -> KernelMetrics:
    """Analytical cycle, bandwidth, and latency estimator based on the paper."""
    cfg = index.cfg
    num = n_vectors if n_vectors is not None else int(index.flat_ids.size)
    d_blocks = max(1.0, cfg.dim / 128.0)
    lcm_qpm_cycles = d_blocks * ((cfg.k_star + cfg.nlist) / 2.0) + 7.0

    # External memory read bandwidth for PQ codes + 32-bit IDs
    len_id_bits = 32.0
    len_pq_bits = float(cfg.pq_code_bits)
    bw_bps = p3 * (len_id_bits + cfg.m * len_pq_bits) * (fmax_mhz * 1e6)
    required_bw_gbps = bw_bps / 1e9

    avg_cluster_len = num / max(1, cfg.nlist)
    total_candidates = int(round(avg_cluster_len * cfg.nprobe))
    dcm_batches = int(np.ceil(total_candidates / max(1, p3)))

    # Approximate total cycles using LCM+QPM overlap and streaming DCM batches
    total_cycles = lcm_qpm_cycles + dcm_batches + (num * cfg.nprobe) / max(1.0, cfg.nlist * p3)
    est_latency_ms = (total_cycles / (fmax_mhz * 1e6)) * 1e3

    return KernelMetrics(
        lcm_qpm_cycles=lcm_qpm_cycles,
        dcm_batches=dcm_batches,
        total_candidates_scored=total_candidates,
        required_bw_gbps=required_bw_gbps,
        est_latency_ms=est_latency_ms,
    )


def search_ivfpq(index: IVFPQIndex, query: np.ndarray, p3: int = 16) -> Tuple[np.ndarray, np.ndarray, KernelMetrics]:
    """Runs IVF coarse selection, PQ distance table lookup, and DCM + Top-K II search."""
    cfg = index.cfg
    ivf_dists = index.compute_ivf_distances(query)
    selected_cids, _ = top_k_1_select(ivf_dists, cfg.nprobe)

    acc = TopK2Accumulator(cfg.top2_k)
    total_scored = 0
    total_batches = 0

    for cid in selected_cids:
        start = int(index.cluster_offsets[cid])
        length = int(index.cluster_lengths[cid])
        if length == 0:
            continue

        dist_table = index.compute_pq_dist_table(query, index.ivf_centroids[cid])
        ids_slice = index.flat_ids[start : start + length]
        codes_slice = index.flat_codes[start : start + length]

        for b_start in range(0, length, p3):
            b_end = min(b_start + p3, length)
            b_ids, b_dists = dcm_batch_distances(
                codes_slice[b_start:b_end],
                ids_slice[b_start:b_end],
                dist_table,
            )
            acc.update(b_ids, b_dists)
            total_scored += b_end - b_start
            total_batches += 1

    fmax = 250.0 if cfg.precision == "int16" else 100.0
    base = estimate_hardware_metrics(index, p3=p3, fmax_mhz=fmax)
    metrics = KernelMetrics(
        lcm_qpm_cycles=base.lcm_qpm_cycles,
        dcm_batches=total_batches,
        total_candidates_scored=total_scored,
        required_bw_gbps=base.required_bw_gbps,
        est_latency_ms=base.est_latency_ms,
    )
    return acc.ids, acc.dists, metrics
