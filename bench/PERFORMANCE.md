# Reproducible descriptor benchmark

Build with `make bench` or CMake's `rvsp_bench` target. No dataset download or
Python package is required. The existing `bench.c/run_bench.sh` remain available
for raw kernel experiments, FP64/INT8 and Matrix Market datasets.

```sh
make -j4 bench OPENMP=1
python3 bench/run_suite.py --binary current=bin/bench/spgemm_bench \
  --output bench/results/host-01 --modes numeric end-to-end \
  --flags='-O3 -flto -march=native -fopenmp'
python3 bench/summarize_suite.py bench/results/host-01/raw.csv \
  --output bench/results/host-01/summary.csv
```

Specify the actual compiler with `--compiler` and exact flags with `--flags`.
On Windows, use the `.exe` binary and an installed GCC path. Metadata records
compiler version, host/CPU, affinity, relevant OpenMP settings, Git revision and
dirty state, binary SHA256, commands, seed and unavailable configurations.
Output directories must be new; raw evidence is never silently overwritten.

Source archives retain `SOURCE_REVISION` through Git export substitution.
Metadata prefers a valid exported source revision over an unrelated parent Git
checkout and records `source_revision_origin` and `git_context_revision`
separately. Git status can describe that parent, not the extracted archive;
the platform inventory also records a normalized source-tree fingerprint.
Missing Git/version metadata commands are recorded as unavailable rather than
preventing an already-built binary from running.

## Timing boundaries

* `numeric`: reusable descriptor, caller-owned output/scratch, structure copy,
  numeric initialization/execution and argument checks. No analysis/allocation.
  Each timed sample is a batch, with validation after the batch, outside timing.
* `values`: output binding outside timing, then checked values-only execution.
  It omits index copies and requires stable immutable output indices. This API
  is unavailable in the original revision. Keep it separate from `numeric`;
  comparisons across these modes perform different API work.
* `end-to-end`: create/set algorithm, analyze, allocate, execute and release.
  Every fresh result is validated between the timed compute and release segments.
  This uses four clock reads per operation; numeric uses two per batch. Compare
  like modes. These end-to-end calls include the inspector/executor lifecycle,
  not an unrelated legacy raw wrapper.
* `analysis_s`: one separately timed work-estimation call per process, after
  descriptor creation and before output allocation. Summary is over processes.

Reference results come from preserved scalar one-shot SpGEMM. Compiler memory
barriers expose all output stores between batch iterations, including under
LTO; the SpGEMM checksum also consumes a value. Validation checks canonical structure exactly
and values with absolute/relative FP32 tolerances. Failures abort rather than
emitting successful timings. Unavailable kernels exit 77 and are recorded as
skipped, never timed. Run scalar correctness tests independently as well.

The default is 3 randomized process blocks, 3 warmup batches, 7 measured batches
per block, 20 executions per batch, fixed seed 42. Kernel/process order is
shuffled per block. Matrices and caches are warm; there is no cache flush or
frequency/affinity control. Record any external controls. Do not present these
defaults as a controlled hardware performance certification.

## Workloads and diagnostics

All new harness workloads are FP32 and reproducibly generated with xorshift32
(nonzero seed) from canonical
rows: tiny, random uniform, banded, contiguous blocks, long-tail row lengths,
hypersparse wide output, and adversarial hash collisions. Stored numerical
zeros are intentional. Long-tail is a synthetic skew pattern, not a claimed
power-law dataset. Dimensions, actual nnz, intermediate products, selected
kernel and workspace accompany every sample. A noncryptographic signature
includes both input structures and value bits; analysis rejects comparisons
with different signatures, even if their dimensions/nnz match. FLOPs use the exact convention
2*intermediate_products. `retained_payload_bytes` counts logical plan arrays;
it excludes allocator slack, descriptor metadata and temporary symbolic peaks.
Workspace bytes are the actual required caller allocation, including threads.
The `occupancy` fixture keeps 512 products in every output row while only the
first eighth of rows has 512 distinct columns; the remaining rows have 64.
It separates per-partition scratch growth from unequal product work. Its FP32
hash requirement is 8,192 / 9,216 / 11,264 / 15,360 bytes for requested teams
1 / 2 / 4 / 8, including padding. The former global-maximum scheme needed
8,192 / 16,384 / 32,768 / 65,536. These counts do not establish latency gains.
Platform scaling summaries include actual required scratch, the serial size
and their ratio alongside timing/team observations. Empty partitions may need
no scratch. Retained payload also includes partition offsets/capacities.
Peak process RSS and memory-controller traffic are not collected.
The original-revision harness emits zero for unavailable retained-payload
statistics; this is not a measurement of zero plan memory. `threads` is requested
team size. New CSVs also record planned/last observed actual teams, and min/max
for end-to-end timed plans; numeric batches observe only their last operation.
Historical CSVs lack those observations. See [benchmark additions](../docs/benchmark_revision_notes.md).

Summaries report medians, p05/p95, hierarchical bootstrap 95% intervals (resample
process blocks, then samples within them), workspace and structural GFLOP/s.
Speedup compares scalar in the same binary/case/mode/thread/seed/batch/datatype
group. Inconsistent work is rejected. Intervals cannot correct uncontrolled
frequency, virtualization, correlated noise or unrepresentative matrices.
Small synthetic cases are diagnostics, not evidence of industry competitiveness.

## Compare with the original revision

Build the original library in a separate directory; preserve flags/compiler and
hardware. Compile this harness with its old headers and `RVSP_BENCH_BASELINE`:

```sh
git archive 60177a5 > build/baseline.tar
mkdir -p build/baseline-src
tar -xf build/baseline.tar -C build/baseline-src
make -C build/baseline-src -j4 OPENMP=1
gcc -O3 -march=native -flto -fopenmp -DRVSP_BENCH_BASELINE \
  -Ibuild/baseline-src/include bench/spgemm_bench.c \
  build/baseline-src/lib/librvsparse.a -lm -o build/baseline-bench
python3 bench/run_suite.py --binary original=build/baseline-bench \
  --binary current=bin/bench/spgemm_bench --output bench/results/revisions-01 \
  --modes numeric end-to-end --flags='-O3 -flto -march=native -fopenmp'
python3 bench/summarize_suite.py bench/results/revisions-01/raw.csv \
  --baseline-label original --output bench/results/revisions-01/revision-summary.csv
```

The baseline path uses the original unsized compute API; the current path uses
the checked API. New kernels in an old binary are correctly unavailable.
Do not use old object files with new headers or compare binaries built with
different flags without documenting that confounder.

## Regression checks and native RISC-V

`--fail-regression .10` optionally fails a summary when the entire speedup
interval implies a >10% slowdown. Use it on dedicated, controlled native runs;
generic CI performs only correctness/smoke checks. Thread scaling must explicitly
compare 1-thread/nt-thread latencies and report efficiency speedup/nt; ordinary
kernel speedups intentionally never mix thread counts.

Use native RVV hardware for performance. QEMU validates function across VLEN
and vector availability only. External SuiteSparse/GraphBLAS/Eigen/oneMKL
comparisons require installed adapters, identical arithmetic/zero semantics,
timing boundaries, precision and hardware. No unavailable competitor results
are invented. Matrix Market and large real-world suites remain necessary
before changing performance defaults.

## Controlled tuning search

```sh
python3 bench/tune.py --binary bin/bench/spgemm_bench \
  --output bench/results/tuning-01 --candidate-threads 1 2 4 \
  --flags='-O3 -flto -march=native -fopenmp'
```

The default bounded search covers 8 algorithms (including 3 distinct LMUL
variants) and 3 team sizes, at most 24 configurations per matrix. It records
unsupported ISA/team configurations, writes all raw samples/metadata, summaries,
median scaling efficiency and a per-case candidate profile. It never applies a
profile to AUTO or replaces a kernel. Smallest observed median is not proof of
general superiority; validate on held-out matrices and native target hardware.

A separate nine-build threshold/unroll grid is emitted as proposed compiler
flags. Compile each configuration in its own output directory and benchmark it
with the same protocol before accepting it. These compile-time proposals are
not reported as measured experiments. Cache tiling, prefetch and more complex
cost-model training remain future work.

## Conversion costs and format amortization

```sh
make bench
python3 bench/run_formats.py --binary bin/bench/formats_bench \
  --output bench/results/formats-01 --flags='-O3 -flto -march=native'
```

Three deterministic FP32 datasets (banded, fully populated 4x4 blocks, irregular
rows) compare CSR, CSC conversion, BSR4x4, SELL4-sigma32, SELL8-sigma64 and ELL.
Every conversion is checked by exact CSR round trip. SpMV is checked against
scalar CSR. CSC has no SpMV executor and emits a blank compute field.

Conversion timing includes allocation/construction, excludes validation and
destruction, and uses warm allocation/cache state after warmups. SpMV timing
includes each public wrapper's validation; SELL therefore includes permutation
validation scratch allocation. Formats are shuffled between process blocks.
The summary records padded slots, logical payload bytes, hierarchical bootstrap
intervals, scalar SpMV ratios and `ceil(conversion/(CSR_time-format_time))`
break-even counts. A slower format has no break-even count. These are local
estimates for these workloads/boundaries, not universal format recommendations.
Payload excludes descriptors, allocator slack and validation/transient peaks.
