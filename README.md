# IVF-PQ Index Builder --- Software Model

A Python implementation for the **indexing stage** of an **Inverted File with Product Quantization (IVF-PQ)** approximate nearest-neighbor search (ANNS) system. Inspired by the indexing pipeline in Song et al. (_IEEE TVLSI_, June 2025), this repository trains IVF and PQ codebooks, applies optional global `int16` affine quantization, and exports compressed PQ-encoded datasets in both original and cluster-contiguous memory layouts.

> **Current status:** Only the **IVF-PQ index stage** (quantizer fitting, k-means codebook training, residual computation, PQ encoding, and `.npz`/`.npy` export) and SIFT dataset loading utilities are currently implemented. Query-stage search (`nprobe` selection, ADC distance tables, Top-K logic), recall evaluation, synthetic data fallback, and FPGA/RTL hardware models are **not** included in this codebase.

## 1. Project overview

The implementation covers the four steps of the IVF-PQ **Index Stage**:

1. **Global affine quantization (`Quantizer`):** Fits a single global scale and offset over the training vectors (`int16` mode maps the observed range to `[-32767, 32767]`, while `float32` acts as a pass-through) and transforms both training and database vectors into the target domain.
2. **IVF coarse clustering:** Runs batched k-means (`_kmeans`) on the quantized training vectors to produce `nlist` coarse centroids (`ivf_centroids`) and computes residual vectors (`x - centroid`).
3. **PQ codebook training:** Splits residual vectors into `m` subvectors of dimension `d_sub = dim // m` and independently trains a `k_star`-centroid codebook (`pq_codebook`) for each subspace via k-means.
4. **Database encoding & layout generation:** Assigns every database vector to its nearest IVF centroid (`ivf_assignments`), encodes its residual into `m` PQ indices (`pq_codes`, stored as `uint8` when `k_star <= 256` or `uint16` otherwise), and builds a cluster-contiguous layout (`flat_codes`, `flat_ids`, `cluster_offsets`, `cluster_lengths`) matching external-memory block storage.

## 2. Current implementation

| Component         | Current functionality                                                                                                                                                           |
| :---------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `src/index.py`    | `IVFPQConfig` validation, `Quantizer` (`float32` / `int16`), batched k-means (`_kmeans`, `_assign_nearest`), `IVFPQIndex` build/summary/save (`.npz` archive + `_pq_codes.npy`) |
| `src/datasets.py` | Readers for `.fvecs` (`read_fvecs`) and `.ivecs` (`read_ivecs`) files and `load_sift_dataset` loader with optional row limits                                                   |
| `run_bench.py`    | CLI script to load a SIFT-formatted dataset, build an `IVFPQIndex`, measure build time, print index summary metadata, and export artifacts to disk                              |

### Supported modes and parameters

All configuration options are defined in `IVFPQConfig` (`src/index.py`) and exposed via CLI flags in `run_bench.py`:

- **Precision (`--precision`):** `int16` (default) or `float32`.
- **Vector dimension (`dim`):** Inferred automatically from the loaded database vectors (`dim` must be positive and divisible by `m`).
- **IVF clusters (`--nlist`):** Number of coarse Voronoi centroids (default: `1024`).
- **PQ subvectors (`--m`):** Number of subvector partitions per vector (default: `32`).
- **PQ centroids per subvector (`--k-star`):** Codebook size per subspace (default: `1024`, requiring `ceil(log2(k_star)) = 10` bits per code).
- **K-means parameters (`--iterations`, `--batch-size`, `seed`):** Training iterations (default: `20`), assignment batch size (default: `8192`), and RNG seed (default: `42`).

## 3. Repository layout

`run_bench.py` supports importing from a `src` package (with a fallback to top-level imports if run directly alongside `datasets.py` and `index.py`):

```text
project-root/
├── src/
│   ├── __init__.py
│   ├── datasets.py
│   └── index.py
├── data/
│   └── sift/
│       ├── sift_base.fvecs
│       ├── sift_learn.fvecs        # optional; falls back to base vectors if absent
│       ├── sift_query.fvecs
│       └── sift_groundtruth.ivecs
├── output/                         # generated index files (.npz and _pq_codes.npy)
├── run_bench.py
└── README.md
```

Keep large dataset files and generated `output/` artifacts out of version control.

## 4. Requirements

- **Python 3.10 or later** (uses `str | Path` union type annotations).
- **NumPy** (the only third-party dependency across all modules).

Install NumPy:

```bash
python -m pip install numpy
```

If you are using a virtual environment on Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install numpy
```

If PowerShell blocks script execution, use Command Prompt instead:

```cmd
venv\Scripts\activate.bat
```

## 5. Building an index

Run the indexing script from the project root with default settings:

```bash
python run_bench.py
```

### Command-line options

```bash
python run_bench.py \
  --data-dir data/sift \
  --prefix sift \
  --output output/ivfpq_int16.npz \
  --precision int16 \
  --nlist 1024 \
  --m 32 \
  --k-star 1024 \
  --iterations 20 \
  --batch-size 8192
```

For quick smoke tests on a subset of vectors, limit the number of loaded rows:

```bash
python run_bench.py --max-base 10000 --max-learn 5000 --nlist 64 --k-star 64
```

### Dataset expectations

`load_sift_dataset` reads `<prefix>_base.fvecs`, `<prefix>_query.fvecs`, and `<prefix>_groundtruth.ivecs` from `--data-dir` (downloaded from [Hugging Face](https://huggingface.co/datasets/qbo-odp/sift1m/tree/main?utm_source=chatgpt.com), originally from the [TEXMEX SIFT1M corpus](http://corpus-texmex.irisa.fr/)).

- In `run_bench.py`, `max_queries=0` and `require_learn=False` are passed.
- If `<prefix>_learn.fvecs` exists, it is used to fit the quantizer and train the IVF/PQ codebooks; otherwise, `IVFPQIndex.build()` trains directly on the base database vectors.
- Note that the training set must contain at least `max(nlist, k_star)` vectors.

## 6. Exported outputs & metrics

Running `run_bench.py` saves two files and prints index metadata and build time to the console:

1. **Compressed index archive (`--output`, default `output/ivfpq_int16.npz`):** Contains `dim`, `m`, `d_sub`, `k_star`, `nlist`, `precision`, `pq_code_bits`, `quantizer_scale`, `quantizer_offset`, `ivf_centroids`, `pq_codebook`, `ivf_assignments`, `pq_codes`, `cluster_offsets`, `cluster_lengths`, `flat_ids`, and `flat_codes`.
2. **Standalone PQ codes (`<output_stem>_pq_codes.npy`):** Saved alongside the `.npz` file by default (`save_codes_npy=True`).

### Console summary fields

| Output field                        | Meaning                                                                                          |
| :---------------------------------- | :----------------------------------------------------------------------------------------------- |
| `database_vectors`                  | Number of encoded database vectors (`N`)                                                         |
| `dimension`                         | Input vector dimension (`D`)                                                                     |
| `ivf_clusters`                      | Number of IVF centroids (`nlist`)                                                                |
| `pq_subvectors`                     | Number of PQ subspaces (`m`)                                                                     |
| `pq_centroids_per_subvector`        | Number of PQ centroids per subspace (`k_star`)                                                   |
| `bits_per_pq_code`                  | Bit width per PQ code (`ceil(log2(k_star))`)                                                     |
| `pq_codes_shape` / `pq_codes_dtype` | Shape `(N, m)` and storage type (`uint8` or `uint16`) of `pq_codes`                              |
| `precision`                         | Arithmetic precision used (`int16` or `float32`)                                                 |
| `build_time_seconds`                | Wall-clock time (`time.perf_counter()`) to fit quantizer, train k-means, and encode the database |

## 7. Current limitations and next steps

- **No query-time search yet:** `src/index.py` explicitly omits query-time IVF coarse search (`nprobe`), ADC distance-table generation, Top-K sorting, and Recall@K evaluation.
- **No hardware/RTL or analytical latency models:** Cycle counts, memory bandwidth estimates, and Verilog/FPGA implementations are not yet part of this repository.
- **No synthetic dataset fallback:** A valid `.fvecs` base file must exist on disk before running `run_bench.py`.
- **Future additions:** Implement the query pipeline (LCM/QPM/DCM software equivalent), add Recall@K evaluation against `sift_groundtruth.ivecs`, add unit tests for quantization/k-means/serialization, and validate against the FPGA architecture parameters.
