"""Tests for IVF-PQ training and database encoding only."""
import numpy as np
try:
    from src.index import IVFPQConfig, IVFPQIndex
except ModuleNotFoundError:
    from index import IVFPQConfig, IVFPQIndex


def test_build_and_encode_shapes():
    rng = np.random.default_rng(0)
    db = rng.standard_normal((400, 128), dtype=np.float32)
    learn = rng.standard_normal((400, 128), dtype=np.float32)

    for precision in ("float32", "int16"):
        cfg = IVFPQConfig(
            dim=128, m=32, k_star=32, nlist=16,
            precision=precision, kmeans_iterations=3, batch_size=64,
        )
        index = IVFPQIndex(cfg)
        index.build(db, train_vectors=learn)

        assert index.ivf_centroids.shape == (16, 128)
        assert index.pq_codebook.shape == (32, 32, 4)
        assert index.ivf_assignments.shape == (400,)
        assert index.pq_codes.shape == (400, 32)
        assert index.cluster_lengths.sum() == len(db)
        assert index.flat_codes.shape == (400, 32)
        assert np.all(index.pq_codes < cfg.k_star)


def test_save_outputs(tmp_path):
    rng = np.random.default_rng(1)
    db = rng.standard_normal((100, 8), dtype=np.float32)
    cfg = IVFPQConfig(dim=8, m=2, k_star=8, nlist=4,
                      kmeans_iterations=2, batch_size=32)
    index = IVFPQIndex(cfg)
    index.build(db)
    output = tmp_path / "index.npz"
    index.save(output)
    assert output.exists()
    assert (tmp_path / "index_pq_codes.npy").exists()
    with np.load(output) as saved:
        assert saved["pq_codes"].shape == (100, 2)
        assert saved["ivf_centroids"].shape == (4, 8)
