# IVF-PQ Vector Search Accelerator --- Software Model

A Python implementation and benchmarking framework for an **Inverted
File with Product Quantization (IVF-PQ)** approximate nearest-neighbour
search system. The project models the main stages of an IVF-PQ search
datapath and includes analytical estimates for selected
hardware-oriented metrics.

> **Current status:** The software model, SIFT dataset loading
> utilities, benchmark flow, and a basic build/query test are
> implemented. The hardware metrics are currently analytical estimates;
> this repository does not yet contain an RTL implementation or
> FPGA/ASIC synthesis results.

## 1. Project overview

The implementation follows this search flow:

1.  **IVF coarse search:** Calculate the query's distance to the IVF
    centroids and select the `nprobe` closest clusters (Top-K I).
2.  **PQ distance-table generation:** Compute lookup distances for each
    subvector and each PQ codeword, relative to the selected IVF
    centroid.
3.  **Candidate scanning (ADC):** Read the PQ codes belonging to the
    selected clusters in batches and obtain approximate distances
    through lookup-table accesses.
4.  **Top-K II selection:** Maintain and update the best `top2_k`
    candidates while processing the batches.

The index stores vectors as cluster-contiguous PQ-code blocks, alongside
their original vector IDs. This supports sequential batch scanning in
the software model.

## 2. Current implementation

  -----------------------------------------------------------------------
  Component                           Current functionality
  ----------------------------------- -----------------------------------
  `src/index.py`                      IVF-PQ configuration, float32/int16
                                      quantization, k-means training, IVF
                                      assignment, PQ codebook training,
                                      PQ encoding, cluster-contiguous
                                      storage, index save/load, exact
                                      k-NN and recall@K utilities

  `src/kernels.py`                    Top-K I selection, PQ ADC
                                      batch-distance calculation,
                                      two-stage Top-K II accumulator,
                                      search pipeline, and analytical
                                      cycle/bandwidth/latency estimation

  `src/datasets.py`                   Readers for `.fvecs` and `.ivecs`
                                      files and a SIFT dataset loader

  `run_bench.py`                      SIFT or synthetic-data benchmark,
                                      precision and `nlist` sweep, index
                                      caching, recall and timing
                                      measurements, CSV export

  `test_ivfpq.py`                     Basic test of index construction,
                                      internal array shapes, cluster
                                      population, and query output shapes
                                      for float32 and int16 modes
  -----------------------------------------------------------------------

### Supported modes and parameters

-   **Precision:** `float32` and `int16`.
-   **Vector dimension:** Configurable; the current test uses 128
    dimensions.
-   **Product Quantization:** Configurable number of subvectors (`m`)
    and codewords per subspace (`k_star`).
-   **IVF:** Configurable number of coarse clusters (`nlist`) and
    clusters probed per query (`nprobe`).
-   **Candidate batch size:** `p3`, used when scanning PQ codes.
-   **Final result count:** Configurable through `top2_k`.

The configuration and implementation are in `src/index.py`.

## 3. Repository layout

The source files use imports from a `src` package. A corresponding
project layout is:

``` text
project-root/
├── src/
│   ├── __init__.py
│   ├── datasets.py
│   ├── index.py
│   └── kernels.py
├── data/
│   ├── sift/
│   │   ├── sift_base.fvecs
│   │   ├── sift_learn.fvecs
│   │   ├── sift_query.fvecs
│   │   └── sift_groundtruth.ivecs
│   └── cache/
├── results/
├── test_ivfpq.py
├── run_bench.py
└── README.md
```

Keep large dataset files and generated cache/results out of Git unless
the project specifically requires them. The exact folder layout may be
adjusted as the project develops.

## 4. Requirements

-   Python 3.10 or later (the code uses modern type-hint syntax).
-   NumPy
-   Matplotlib and Pandas may be installed in the development
    environment, but the currently supplied IVF-PQ source files
    primarily require NumPy.

Install the required package:

``` bash
python -m pip install numpy
```

If you are using a virtual environment on Windows PowerShell:

``` powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install numpy
```

If PowerShell blocks virtual-environment activation, you can use Command
Prompt instead:

``` cmd
venv\Scripts\activate.bat
```

## 5. Running the test

From the project root, run:

``` bash
python -m pytest -q
```

If `pytest` is not installed:

``` bash
python -m pip install pytest
```

The current test builds a small synthetic database of 400 vectors with
128 dimensions. It checks both `float32` and `int16` precision modes,
verifies key IVF/PQ array shapes and confirms that a query returns five
IDs and five distances.

You can also run the test file directly:

``` bash
python test_ivfpq.py
```

Note: running the file directly only defines the test function; use
`pytest` to execute it.

## 6. Running the benchmark

Run the benchmark from the project root:

``` bash
python run_bench.py
```

### Dataset mode

The benchmark looks for the SIFT files under `data/sift/`:

-   `sift_base.fvecs`
-   `sift_learn.fvecs`
-   `sift_query.fvecs`
-   `sift_groundtruth.ivecs`

The current benchmark requests the learn file (`require_learn=True`) and
evaluates up to 200 queries. The dataset loader supports limiting the
number of base, learn, and query vectors.

If the base SIFT file is not found, the script falls back to synthetic
128-dimensional data. In that fallback mode it uses a smaller `nlist`
sweep and computes exact ground truth for the generated queries.

### Current benchmark sweep

The supplied benchmark runs both precision modes:

-   `float32`
-   `int16`

For SIFT data, it sweeps `nlist` over:

``` python
[1024, 600, 400, 150, 80]
```

For the synthetic fallback, it uses:

``` python
[64, 32]
```

The current run uses `nprobe=20`, `p3=16`, and `top2_k=10`. These are
experiment settings in `run_bench.py` and can be changed there.

### Outputs

-   Trained indexes are cached under `data/cache/` as compressed `.npz`
    files.
-   Benchmark results are written to `results/sift_sweep.csv`.
-   The console reports index build/load time, Python query time,
    Recall@10, estimated bandwidth, and estimated hardware latency.

The benchmark reuses a cached index when a matching cache file exists.
Delete the relevant cache file if you want to force the index to be
rebuilt after changing training-related settings or implementation code.

## 7. Metrics currently reported

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Build/load time                     Time taken to build an index or
                                      load it from cache

  Python query time                   Average measured query execution
                                      time in the Python implementation

  Recall@10                           Fraction of the exact top-10
                                      neighbours recovered by the
                                      approximate search

  Estimated bandwidth                 Analytical estimate based on batch
                                      size, ID width, PQ-code width, and
                                      assumed clock frequency

  Estimated hardware latency          Analytical cycle-based estimate
                                      using the model's assumptions
  -----------------------------------------------------------------------

**Important distinction:** Python query time is a software execution
measurement. Estimated bandwidth and hardware latency are model outputs,
not measurements from a synthesized circuit. They should not be
presented as FPGA/ASIC implementation results.

## 8. Current limitations and next steps

The following are natural next steps; they are not claimed as completed
features:

-   Validate recall and runtime on the full intended SIFT dataset.
-   Run controlled experiments across `nlist`, `nprobe`, `k_star`,
    precision, and `p3`.
-   Verify the analytical hardware equations against the reference paper
    and document all assumptions.
-   Add correctness tests for distance calculations, Top-K ordering,
    save/load consistency, and recall calculation.
-   Add repeated benchmark runs and summary statistics.
-   Develop and validate an RTL/hardware implementation if
    hardware-level results are required.
-   Compare software estimates with synthesis, timing, resource, and
    power reports once an RTL implementation is available.

## 9. Reproducibility notes

-   The index configuration has a random seed (`seed`, default `42`).
-   The benchmark uses fixed random seeds for synthetic data.
-   Record the dataset version, parameter values, software versions, and
    cache state when comparing results.
-   Do not compare a cached-index run with a fresh-build run as though
    their build times measured the same operation.

## 10. Project status

This repository currently represents the **Python algorithmic model and
preliminary benchmarking stage** of the IVF-PQ project. It provides a
working foundation for experimenting with IVF-PQ search behaviour and
hardware-oriented performance estimates. Further validation and hardware
implementation are required before drawing conclusions about actual
accelerator performance.
