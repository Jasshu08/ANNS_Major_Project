"""Build an IVF-PQ index and export the quantized database. No query search."""
import argparse
import time
from pathlib import Path

try:
    from src.datasets import load_sift_dataset
    from src.index import IVFPQConfig, IVFPQIndex
except ModuleNotFoundError:
    from datasets import load_sift_dataset
    from index import IVFPQConfig, IVFPQIndex


def main():
    parser = argparse.ArgumentParser(description="Train IVF-PQ and encode a dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data/sift"))
    parser.add_argument("--prefix", default="sift")
    parser.add_argument("--output", type=Path, default=Path("output/ivfpq_int16.npz"))
    parser.add_argument("--precision", choices=("float32", "int16"), default="int16")
    parser.add_argument("--nlist", type=int, default=1024)
    parser.add_argument("--m", type=int, default=32)
    parser.add_argument("--k-star", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--max-base", type=int, default=None,
                        help="Optional database limit for a quick test")
    parser.add_argument("--max-learn", type=int, default=None,
                        help="Optional training-set limit")
    args = parser.parse_args()

    db, learn, _, _ = load_sift_dataset(
        args.data_dir, prefix=args.prefix,
        max_base=args.max_base, max_learn=args.max_learn,
        max_queries=0, require_learn=False,
    )
    if db.size == 0:
        raise FileNotFoundError(f"No database vectors found in {args.data_dir}")
    print(f"Database: {db.shape}; training: {learn.shape if learn is not None else db.shape}")

    cfg = IVFPQConfig(
        dim=db.shape[1], m=args.m, k_star=args.k_star,
        nlist=args.nlist, precision=args.precision,
        kmeans_iterations=args.iterations, batch_size=args.batch_size,
    )
    index = IVFPQIndex(cfg)
    start = time.perf_counter()
    index.build(db, train_vectors=learn)
    elapsed = time.perf_counter() - start
    index.save(args.output)

    print("\nIVF-PQ indexing complete")
    for key, value in index.summary().items():
        print(f"{key}: {value}")
    print(f"build_time_seconds: {elapsed:.2f}")
    print(f"saved_index: {args.output}")
    print(f"saved_codes: {args.output.with_name(args.output.stem + '_pq_codes.npy')}")


if __name__ == "__main__":
    main()
