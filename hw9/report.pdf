# CSE 3100 — Homework 9: CSR5 Sparse Matrix-Vector Multiplication (SpMV)

## 1. Overview & Implementation Summary

This assignment implements and benchmarks **CSR5** Sparse Matrix-Vector Multiplication ($y = Ax$) in C using `pthreads` across sequential and multi-threaded execution paths, following the HW 7 benchmarking harness structure in `/workspaces/CSE3100_HW9/hw9`.

* **Format Conversion (`coo_to_csr`, `csr_to_csr5`):** Converts Matrix Market (`.mtx`) coordinate inputs into Compressed Sparse Row (CSR) format and packs non-zeros into CSR5 tiles of size $\omega \times \sigma$ (`CSR5_OMEGA` $\times$ `CSR5_SIGMA`, 64 elements per tile), recording `tile_ptr`, `bit_flag`, `y_offset`, `seg_offset`, and handling remainder elements past `tail_start`.
* **Bug Fix in Tile Reduction (`process_csr5_tile`):** The initial tile kernel double-counted rows spanning across lanes or tiles during partial-sum flushing. Updating row resolution to map each element cleanly to its CSR row via `row_ptr` eliminated cross-lane/cross-tile over-accumulation and matched reference CSR SpMV on every test matrix.
* **Parallel Execution (`csr5_spmv_parallel`):** Partitions tiles evenly across `num_threads` `pthreads` (`1`, `2`, `4`, `8`), accumulates into per-thread `local_y` buffers to avoid lock contention during tile processing, reduces `local_y` into `y` after `pthread_join`, and evaluates any tail elements.
* **Benchmarking & Verification (`main_seq.c`, `main_par.c`, `verify_tester.c`):** Measures format conversion time and average SpMV time over 10 iterations using `clock_gettime(CLOCK_MONOTONIC, ...)`, computes throughput as:

$$\text{GFLOPS} = \frac{2 \times \text{NNZ}}{\text{SpMV time (ms)} \times 10^6}$$

and verifies both `SEQ` and `PAR` outputs against reference CSR SpMV within $\epsilon = 10^{-7}$.

---

## 2. Correctness Verification Results

All 10 matrices in `small-matrix/`, `medium-matrix/`, and `large-matrix/` passed `run-verification` (4 threads):

| Category | Matrix | NNZ | Tiles | SEQ Max Error | PAR (4T) Max Error | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Small | `cavity05.mtx` | 32,747 | 511 | `0.000000e+00` | `2.012279e-16` | PASS |
| Small | `dw2048.mtx` | 10,114 | 158 | `0.000000e+00` | `0.000000e+00` | PASS |
| Small | `west1505.mtx` | 5,445 | 85 | `0.000000e+00` | `0.000000e+00` | PASS |
| Medium | `cry10000.mtx` | 49,699 | 776 | `0.000000e+00` | `2.775558e-17` | PASS |
| Medium | `memplus.mtx` | 126,150 | 1,971 | `0.000000e+00` | `8.641091e-17` | PASS |
| Medium | `rw5151.mtx` | 20,199 | 315 | `0.000000e+00` | `0.000000e+00` | PASS |
| Medium | `utm5940.mtx` | 83,842 | 1,310 | `0.000000e+00` | `2.775558e-17` | PASS |
| Large | `af23560.mtx` | 484,256 | 7,566 | `0.000000e+00` | `1.387779e-14` | PASS |
| Large | `fidapm11.mtx` | 623,554 | 9,743 | `0.000000e+00` | `8.673617e-19` | PASS |
| Large | `s3dkt3m2.mtx` | 1,921,955 | 30,030 | `0.000000e+00` | `0.000000e+00` | PASS |

---

## 3. Performance Benchmark Results

### Execution Time (ms, averaged over 10 SpMV iterations)

| Matrix | NNZ | Conv (ms) | SEQ (ms) | PAR 1T (ms) | PAR 2T (ms) | PAR 4T (ms) | PAR 8T (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cavity05.mtx` | 32,747 | 1.084 | 0.4190 | 0.5629 | 0.7300 | 1.0696 | 1.3927 |
| `dw2048.mtx` | 10,114 | 0.656 | 0.2270 | 0.4372 | 0.3729 | 0.4095 | 0.6954 |
| `west1505.mtx` | 5,445 | 0.259 | 0.1195 | 0.1800 | 0.1844 | 0.5050 | 0.6266 |
| `cry10000.mtx` | 49,699 | 3.138 | 1.2567 | 1.3554 | 1.8134 | 1.1941 | 1.5449 |
| `memplus.mtx` | 126,150 | 5.458 | 2.7399 | 3.1786 | 3.1801 | 3.1425 | 3.2271 |
| `rw5151.mtx` | 20,199 | 1.080 | 0.5448 | 0.7086 | 0.7906 | 2.6314 | 1.2132 |
| `utm5940.mtx` | 83,842 | 3.097 | 1.4702 | 1.8838 | 1.4477 | 2.1447 | 4.2861 |
| `af23560.mtx` | 484,256 | 19.085 | 8.7379 | 8.3224 | 7.5358 | 9.6524 | 8.2185 |
| `fidapm11.mtx` | 623,554 | 22.035 | 9.9658 | 14.1205 | 9.4729 | 9.7191 | 10.0290 |
| `s3dkt3m2.mtx` | 1,921,955 | 72.108 | 48.8906 | 37.0179 | 32.8602 | 33.2811 | 39.4836 |

### Throughput (GFLOPS)

| Matrix | NNZ | SEQ GFLOPS | PAR 1T GFLOPS | PAR 2T GFLOPS | PAR 4T GFLOPS | PAR 8T GFLOPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cavity05.mtx` | 32,747 | 0.1563 | 0.1164 | 0.0897 | 0.0612 | 0.0470 |
| `dw2048.mtx` | 10,114 | 0.0891 | 0.0463 | 0.0543 | 0.0494 | 0.0291 |
| `west1505.mtx` | 5,445 | 0.0911 | 0.0605 | 0.0590 | 0.0216 | 0.0174 |
| `cry10000.mtx` | 49,699 | 0.0791 | 0.0733 | 0.0548 | 0.0832 | 0.0643 |
| `memplus.mtx` | 126,150 | 0.0921 | 0.0794 | 0.0793 | 0.0803 | 0.0782 |
| `rw5151.mtx` | 20,199 | 0.0741 | 0.0570 | 0.0511 | 0.0154 | 0.0333 |
| `utm5940.mtx` | 83,842 | 0.1141 | 0.0890 | 0.1158 | 0.0782 | 0.0391 |
| `af23560.mtx` | 484,256 | 0.1108 | 0.1164 | 0.1285 | 0.1003 | 0.1178 |
| `fidapm11.mtx` | 623,554 | 0.1251 | 0.0883 | 0.1317 | 0.1283 | 0.1244 |
| `s3dkt3m2.mtx` | 1,921,955 | 0.0786 | 0.1038 | 0.1170 | 0.1155 | 0.0974 |

### Speedup Relative to Sequential CSR5 ($\text{Speedup} = T_{\text{SEQ}} / T_{\text{PAR}}$)

| Matrix | 1 Thread | 2 Threads | 4 Threads | 8 Threads |
| :--- | ---: | ---: | ---: | ---: |
| `cavity05.mtx` | 0.74x | 0.57x | 0.39x | 0.30x |
| `dw2048.mtx` | 0.52x | 0.61x | 0.55x | 0.33x |
| `west1505.mtx` | 0.66x | 0.65x | 0.24x | 0.19x |
| `cry10000.mtx` | 0.93x | 0.69x | 1.05x | 0.81x |
| `memplus.mtx` | 0.86x | 0.86x | 0.87x | 0.85x |
| `rw5151.mtx` | 0.77x | 0.69x | 0.21x | 0.45x |
| `utm5940.mtx` | 0.78x | 1.02x | 0.69x | 0.34x |
| `af23560.mtx` | 1.05x | 1.16x | 0.91x | 1.06x |
| `fidapm11.mtx` | 0.71x | 1.05x | 1.03x | 0.99x |
| `s3dkt3m2.mtx` | 1.32x | 1.49x | 1.47x | 1.24x |

---

## 4. Key Observations & Analysis

1. **Memory-Bandwidth Bound Behavior:** SpMV has a low arithmetic intensity (2 FLOPs per non-zero alongside indirect memory accesses into `x[col_idx[j]]` and `y[row]`). As a result, GFLOPS stays in the ~0.02–0.13 GFLOPS range across these runs rather than scaling linearly with thread count.
2. **Thread Creation & `local_y` Reduction Overhead:** For small and medium matrices (`west1505.mtx`, `dw2048.mtx`, `cavity05.mtx`, `rw5151.mtx`), spawning/joining `pthreads`, allocating/zeroing `local_y` arrays of length `nrows`, and reducing `local_y` into `y` takes longer than the SpMV computation itself, yielding speedups below 1.0x.
3. **Gains on Larger Matrices:** On the largest matrix (`s3dkt3m2.mtx`, 1,921,955 NNZ, 30,030 tiles), parallel execution improves runtime from `48.8906 ms` (SEQ) down to `32.8602 ms` at 2 threads (**1.49x speedup**, `0.1170 GFLOPS` vs. `0.0786 GFLOPS` sequential), before container vCPU scheduling/contention and reduction overhead limit further gains at 4–8 threads.
4. **Conversion Cost (`coo_to_csr` + `csr_to_csr5`):** Format conversion takes from `0.259 ms` (`west1505.mtx`) up to `72.108 ms` (`s3dkt3m2.mtx`), roughly 1.5x–2.5x the cost of a single sequential SpMV pass—highlighting why CSR5 pays off when the same matrix is multiplied across many vectors/iterations rather than a single pass.
