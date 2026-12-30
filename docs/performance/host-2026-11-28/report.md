# Host performance evidence — 2026-11-28

These are observational **x86-64 host measurements**, not native RVV results or
evidence of industry competitiveness. Baseline library: `60177a5`. Current
library and the common benchmark harness: `6af73ce`. All emitted samples passed
structure/value validation. New algorithms remain explicit overrides and
DEFAULT remains scalar SPA.

## Environment and protocol

Intel Core i7-7820HK, four physical cores/eight logical CPUs exposed through
Microsoft WSL2, Linux 6.6.114.1, GCC 13.3.0, glibc 2.39. Both libraries and
the shared harness used `-O3 -flto -march=native -fopenmp`; library warnings and
language flags were `-Wall -Wextra -Wpedantic -std=c11`. There was no CPU pinning,
frequency control or cache flush. No build/test jobs ran during timing.
Warm allocation/cache state and virtualization limit interpretation. CPU topology
is retained in [topology.txt](topology.txt); exact flags, commands, seed,
binary SHA256 and environment are in each metadata JSON.

The revision suite contains **2,940 validated samples**: 21 per available
case/algorithm/mode group, from three randomized process blocks, seven measured
batches/block, 20 executions/batch and three warmup batches. Seed is 42.
New algorithms and values-only execution are unavailable in the original
binary; 336 unavailable process configurations are recorded as skips, without
timings. The bounded tuning grid adds 1,260 validated samples and the format
suite adds 378. Those later suites ran separately, without competing benchmark
processes. Every sample retains its own timing; no samples were removed.

Tables report median microseconds and **hierarchical bootstrap 95% intervals**
(2,000 replicates, seed 2026, resampling process blocks then samples). Speedup is
baseline median/current median. These intervals describe these samples; they
cannot remove temporal drift, frequency changes, correlated VM noise or dataset
bias. The raw files, all algorithms and p05/p95 are retained below.

`numeric` includes checked API dispatch, scratch initialization, output index
copies and numeric execution, without analysis/allocation. Original numeric
uses its original unsized API. `values` omits index copies after explicit output
binding; the original has no corresponding API. `end-to-end` includes plan
creation, analysis, allocation, execution and release, excluding result
validation. Do not compare different modes as equivalent work. The original
estimator counts columns but fills/sorts them on first compute; the new
estimator retains the complete symbolic structure before compute.

The main suite's metadata preserves WSL Git's original dirty report caused by
the Windows CRLF checkout. Windows Git was clean, and WSL Git with
`-c core.autocrlf=true -c core.filemode=false status --porcelain` was also empty.
There were no uncommitted source edits. Tuning/format metadata uses those
process-local Git settings and records a clean tree. Metadata is retained
unchanged. Original `retained_payload_bytes=0` means unavailable, not zero
memory usage. Logical payload/workspace excludes allocator overhead and peak
symbolic/transient memory; RSS and memory-controller traffic were not measured.

## Workloads

All inputs are deterministic canonical FP32 CSR. Stored numerical zeros are
intentional. P counts structural intermediate products; reported work is
exactly 2P FLOPs. Longtail is synthetic skew, not a real power-law graph.


| Case | M x K x N | nnz(A)/nnz(B)/nnz(C) | P |
| --- | --- | --- | --- |
| banded | 256 x 256 x 256 | 2304/4352/6400 | 39168 |
| blocks | 256 x 256 x 512 | 2048/4096/4096 | 32768 |
| collision | 128 x 128 x 65536 | 2048/2048/2048 | 32768 |
| hypersparse | 128 x 128 x 1048576 | 256/512/1024 | 1024 |
| longtail | 192 x 256 x 2048 | 1119/4735/16529 | 19699 |
| tiny | 16 x 16 x 16 | 16/16/16 | 16 |
| uniform | 256 x 256 x 4096 | 2048/2048/16275 | 16384 |


## Reusable scalar numeric execution


| Case | Original us [CI] | Current us [CI] | Speedup [CI] | Scratch bytes old/new |
| --- | --- | --- | --- | --- |
| banded | 44.692 [33.692, 53.923] | 53.258 [39.045, 65.995] | 0.84 [0.59, 1.16] | 2304/1024 |
| blocks | 33.500 [27.610, 45.095] | 43.477 [28.797, 50.444] | 0.77 [0.61, 1.35] | 4608/2048 |
| collision | 162.259 [151.493, 178.191] | 148.812 [139.219, 198.944] | 1.09 [0.79, 1.26] | 589824/262144 |
| hypersparse | 105.082 [90.906, 123.851] | 3.066 [2.975, 4.707] | 34.27 [19.85, 41.62] | 9437184/4194304 |
| longtail | 38.757 [30.117, 48.693] | 46.851 [34.192, 60.092] | 0.83 [0.58, 1.30] | 18432/8192 |
| tiny | 0.064 [0.060, 0.110] | 0.188 [0.151, 0.197] | 0.34 [0.30, 0.73] | 192/64 |
| uniform | 33.990 [27.784, 43.010] | 43.441 [32.363, 54.193] | 0.78 [0.55, 1.13] | 36864/16384 |


## Scalar end-to-end execution


| Case | Original us [CI] | Current us [CI] | Speedup [CI] | Scratch bytes old/new |
| --- | --- | --- | --- | --- |
| banded | 151.653 [121.807, 207.217] | 131.267 [124.658, 239.649] | 1.16 [0.54, 1.61] | 2304/1024 |
| blocks | 105.082 [90.723, 155.022] | 169.703 [151.740, 187.944] | 0.62 [0.52, 0.93] | 4608/2048 |
| collision | 267.653 [253.729, 303.339] | 243.219 [215.417, 277.163] | 1.10 [0.96, 1.37] | 589824/262144 |
| hypersparse | 205.915 [183.068, 319.587] | 48.226 [37.712, 52.626] | 4.27 [3.79, 6.80] | 9437184/4194304 |
| longtail | 268.024 [245.190, 352.880] | 303.375 [282.888, 581.121] | 0.88 [0.46, 1.20] | 18432/8192 |
| tiny | 0.399 [0.376, 0.422] | 0.802 [0.788, 1.343] | 0.50 [0.29, 0.53] | 192/64 |
| uniform | 249.760 [211.131, 775.633] | 371.607 [300.236, 493.579] | 0.67 [0.44, 2.49] | 36864/16384 |


The wide hypersparse case shows the clearest improvement: sparse touched-entry
initialization avoids an N-sized dense sweep, although scalar SPA still reserves
4*N scratch bytes. This is a tiny-output diagnostic, not evidence about all
hypersparse application workloads. The zero-product fast path is tested at
INT32_MAX columns but is not a timed case in this suite.

Tiny numeric execution regresses: the current path performs additional checked
API work and unconditional structure refresh. Their individual costs have not
been isolated. Scalar blocks end-to-end also regresses in these samples. Other
compact cases have lower median revision ratios with broad intervals; report
them as inconclusive/variable rather than guaranteed improvements. Complete
symbolic retention also increases first-analysis work and retained memory.

AUTO selects the same scalar executor on several cases. Timing differences
between those labels are not different mathematical kernels and must not be
marketed as a dispatch optimization. The uncalibrated AUTO heuristic favors
bounded scratch on wide/collision patterns and can select a slower algorithm.
It remains explicit and does not replace DEFAULT.

## Independent mixed-hash experiment

ID 7's multiplicative hash is preserved. ID 12 mixes high bits before masking,
addressing correlated strides at the cost of extra integer instructions.
This comparison uses numeric mode in the current binary, with ID 7 as baseline.


| Case | Original hash us | Mixed hash us [CI] | Hash/mixed speedup [CI] | Mixed scratch bytes |
| --- | --- | --- | --- | --- |
| banded | 167.480 | 324.486 [302.725, 357.115] | 0.52 [0.39, 0.58] | 512 |
| blocks | 94.142 | 130.840 [118.626, 163.863] | 0.72 [0.56, 0.85] | 256 |
| collision | 367.350 | 170.445 [111.609, 189.227] | 2.16 [1.63, 3.30] | 256 |
| hypersparse | 7.315 | 10.248 [8.438, 12.907] | 0.71 [0.46, 0.98] | 128 |
| longtail | 147.744 | 252.720 [171.650, 295.973] | 0.58 [0.34, 1.50] | 32768 |
| tiny | 0.270 | 0.215 [0.188, 0.385] | 1.26 [0.68, 1.58] | 16 |
| uniform | 333.236 | 389.978 [376.533, 430.554] | 0.85 [0.73, 0.96] | 1024 |


Mixed hashing improves the adversarial collision case relative to the original
hash, while adding cost on most ordinary cases. It does not establish superiority
over dense SPA. Keep it as an explicit alternative; no published kernel or AUTO
entry was repointed. Heap/row-local/hash scratch can be much smaller than dense
SPA, but the extra comparisons/probes can cost more time on these small inputs.
The full [current-algorithm summary](spgemm/summary.csv) records every result.

## Inspector cost

Analysis is separately timed once per process, before warmups. These medians are
not combined with numeric latency or presented as isolated kernel speedups.


| Case | Original scalar analysis us | Current scalar analysis us | Current retained payload bytes |
| --- | --- | --- | --- |
| banded | 55.367 | 182.508 | 28684 |
| blocks | 25.759 | 134.108 | 19468 |
| collision | 88.458 | 113.025 | 9740 |
| hypersparse | 611.600 | 654.775 | 5644 |
| longtail | 47.392 | 218.258 | 68432 |
| tiny | 0.458 | 1.375 | 268 |
| uniform | 39.325 | 269.134 | 68184 |


## Requested OpenMP team scaling

The bounded grid measured scalar, mixed hash and AUTO at requested team sizes
1/2/4/8 on uniform, blocks, longtail, hypersparse and collision. All raw files
and configurations are retained. The table shows scalar 1-to-4 scaling through
the four physical cores exposed by the VM. Efficiency is speedup/4. Thread
affinity and hardware utilization were not controlled; the CSV stores requested
team sizes, not actual worker counts. Library tests independently cover reduced
teams. Do not infer memory bandwidth saturation or NUMA behavior from this data.


| Case | 1 thread us | 4 requested threads us | Speedup [CI] | Efficiency | Scratch bytes 1/4 |
| --- | --- | --- | --- | --- | --- |
| blocks | 52.383 | 18.521 | 2.83 [2.09, 4.11] | 70.7% | 2048/8192 |
| collision | 158.904 | 99.775 | 1.59 [0.83, 2.26] | 39.8% | 262144/1048576 |
| hypersparse | 4.698 | 4.840 | 0.97 [0.88, 1.11] | 24.3% | 4194304/16777216 |
| longtail | 55.692 | 22.229 | 2.51 [1.85, 3.13] | 62.6% | 8192/32768 |
| uniform | 47.199 | 24.337 | 1.94 [1.18, 2.35] | 48.5% | 16384/65536 |


These are median-ratio scaling estimates with bootstrap intervals computed from
the separate thread-run blocks; sequential collection and VM noise remain
confounders. Small/hypersparse tasks may not amortize OpenMP launch overhead.
The [full scaling intervals](tuning/scaling-ci.csv) include 2/4/8 requested
threads and all three algorithms. Candidate profiles are observations, never
automatically applied. Heavy-row splitting and parallel symbolic analysis are
still absent.

## Conversion, padding and checked scalar SpMV

Each entry has 21 samples across three process blocks, seven measured batches,
10 operations/batch and three warmup batches. Format order is randomized;
the matrices themselves are identical across blocks. Exact CSR round trips and
SpMV reference validation passed. Conversion includes allocation/construction
and excludes validation/destruction. Public SpMV includes format validation;
SELL/ELL validation allocates permutation scratch. CSC has no executor here.
These boundaries measure public API cost rather than isolated raw math loops.


| Dataset | Format | Padding slots/nnz | Payload bytes | Conversion us | SpMV us | CSR/format ratio |
| --- | --- | --- | --- | --- | --- | --- |
| banded | bsr4x4 | 1.42 | 54788 | 678.884 | 40.031 | 0.80 |
| banded | csc | 1.00 | 73436 | 89.925 | - | - |
| banded | csr | 1.00 | 73436 | 0.000 | 32.038 | 1.00 |
| banded | ell | 1.06 | 81940 | 76.175 | 40.911 | 0.78 |
| banded | sell4-sigma32 | 1.06 | 85000 | 79.658 | 39.114 | 0.82 |
| banded | sell8-sigma64 | 1.06 | 83464 | 100.375 | 40.196 | 0.80 |
| blocks | bsr4x4 | 1.00 | 36868 | 448.983 | 29.535 | 0.94 |
| blocks | csc | 1.00 | 69636 | 77.641 | - | - |
| blocks | csr | 1.00 | 69636 | 0.000 | 27.747 | 1.00 |
| blocks | ell | 1.00 | 73748 | 67.741 | 39.013 | 0.71 |
| blocks | sell4-sigma32 | 1.00 | 76808 | 79.291 | 37.428 | 0.74 |
| blocks | sell8-sigma64 | 1.00 | 75272 | 75.625 | 36.740 | 0.76 |
| irregular | bsr4x4 | 14.46 | 585318 | 738.741 | 334.134 | 0.12 |
| irregular | csc | 1.00 | 82068 | 86.534 | - | - |
| irregular | csr | 1.00 | 77972 | 0.000 | 39.710 | 1.00 |
| irregular | ell | 56.78 | 4202516 | 2616.717 | 53.598 | 0.74 |
| irregular | sell4-sigma32 | 1.24 | 103048 | 100.375 | 43.404 | 0.91 |
| irregular | sell8-sigma64 | 1.48 | 119304 | 117.242 | 49.069 | 0.81 |


No alternative format has a lower median public SpMV latency than CSR in this
run, so none has an observed break-even count. BSR4x4 cuts block-dataset logical
payload (36,868 versus 69,636 bytes), but this does not imply faster execution.
Irregular ELL grows to 4,202,516 bytes versus CSR's 77,972; regular padding can
dominate sparse storage. Format latency confidence intervals and complete
padding/storage metrics are in [formats/summary.csv](formats/summary.csv).
No claim about optimized RVV BSR/SELL can be made: those executors are scalar.

## Reproduction and retained artifacts

* [SpGEMM raw samples](spgemm/raw.csv), [metadata](spgemm/metadata.json),
  [current-algorithm summary](spgemm/summary.csv),
  [revision summary](spgemm/revision-summary.csv), [hash comparison](spgemm/hash-summary.csv).
* [Tuning summary](tuning/summary.csv), [scaling medians](tuning/scaling.csv),
  [scaling intervals](tuning/scaling-ci.csv), [candidate profiles](tuning/recommendations.json).
  `tuning/threads-{1,2,4,8}/` retains each raw CSV and metadata JSON.
* [Format raw samples](formats/raw.csv), [metadata](formats/metadata.json),
  [summary](formats/summary.csv).

Follow [bench/PERFORMANCE.md](../../../bench/PERFORMANCE.md) to build the original
and current binaries in separate directories. Metadata contains the exact run
commands. Run the summarizer on each raw CSV, additionally using
`--baseline-label original` for revision comparisons and
`--baseline-algorithm hash` for the hash comparison. Run
`python3 docs/performance/host-2026-11-28/analyze_evidence.py` to regenerate this
report and its scaling intervals. The script checks that scaling inputs match.

## Remaining evidence

Native RVV performance, LMUL/register-pressure tuning on real processors,
hardware counters, medium/large application matrices, representative graph
datasets, peak memory and matched SuiteSparse/GraphBLAS/Eigen/oneMKL comparisons
remain pending. SpMV/SpMM vector correctness passed emulation, but this suite
does not measure their native vector performance. No energy, bandwidth
saturation, reduced-precision arithmetic or production-readiness claim is made.
Use the [native validation handoff](../../native_rvv_validation.md) to collect
platform results before making target-specific performance recommendations.
