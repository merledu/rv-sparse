# Locality experiment: x86 host evidence — 2026-11-29

Measured revision: `a7c0bb6f3f10a3ac2f5ed92586780e95806d5eae`; last library-source commit
`186444a`. CPU: Intel(R) Core(TM) i7-7820HK CPU @ 2.90GHz. Environment: Linux-6.6.114.1-microsoft-standard-WSL2-x86_64-with-glibc2.39.
Compiler: gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0. Flags: `-Wall -Wextra -Wpedantic -std=c11 -march=native -O3 -flto -fopenmp`.
This is a same-binary scalar comparison on WSL2 x86-64, not a native RVV result.

The runner retained **1890 validated samples**: six deterministic FP32
cases, five available algorithms, three timing modes and 21 samples/group from
three randomized process blocks, seven measured batches/block, ten operations
per batch and three warmup batches. Seed is 42. Both vector-window variants
were unavailable: 108 process configurations record SKIP,
without timings. No other build/test/benchmark jobs ran during these measurements.
Warm allocation/cache state, uncontrolled frequency, no affinity pinning and
virtualization limit interpretation. No samples were dropped.

The summary uses 2,000 hierarchical bootstrap replicates (seed 2026): process
blocks then within-block samples. Tables show median microseconds and 95%
intervals. Speedup is same-case/mode scalar SPA median divided by window median.
The intervals cannot correct correlated VM noise or dataset bias. Raw input
signatures, correctness, compiler/binary SHA256, commands and both ordinary and
explicitly CRLF-normalized Git status are preserved in metadata. The normalized
view is clean; ordinary WSL Git reports Windows checkout line endings.

All requested/planned/last observed teams were one; end-to-end min/max also
observed one throughout each batch. Numeric/values modes observe only their last
operation. This run makes no parallel scaling claim. Structural FLOPs use
exactly 2P, including explicit numerical zeros. Logical workspace/plan payload
exclude allocator overhead, symbolic/transient peaks and process RSS.

## Workloads and scratch

`wide` has scattered B columns and many occupied windows. `overlap` uses 32 A
contributions to a common 64-column B support at columns 4093..4156, deliberately
crossing a window boundary. They are synthetic controls, not application data.
Other workload generators/signatures are unchanged from the previous suite.


| Case | M x K x N | P / output nnz | SPA/window scratch bytes | Window retained bytes |
| --- | --- | --- | --- | --- |
| banded | 256 x 256 x 256 | 39168 / 6400 | 1024/1060 | 28684 |
| blocks | 256 x 256 x 512 | 32768 / 4096 | 2048/2080 | 19468 |
| collision | 128 x 128 x 65536 | 32768 / 2048 | 262144/16448 | 9740 |
| hypersparse | 128 x 128 x 1048576 | 1024 / 1024 | 4194304/16392 | 5644 |
| overlap | 256 x 512 x 262144 | 524288 / 16384 | 1048576/16512 | 68620 |
| wide | 256 x 512 x 262144 | 524288 / 522263 | 1048576/16512 | 2092136 |


## numeric


| Case | SPA median us | Window us [CI] | SPA/window ratio [CI] |
| --- | --- | --- | --- |
| banded | 49.848 | 59.363 [55.743, 68.530] | 0.84 [0.56, 0.98] |
| blocks | 32.899 | 72.041 [52.415, 91.007] | 0.46 [0.32, 0.68] |
| collision | 139.407 | 83.591 [64.653, 87.661] | 1.67 [1.52, 2.20] |
| hypersparse | 2.998 | 13.282 [13.117, 16.802] | 0.23 [0.18, 0.30] |
| overlap | 390.298 | 677.692 [655.985, 719.446] | 0.58 [0.53, 0.62] |
| wide | 2054.461 | 7131.163 [6811.356, 7783.069] | 0.29 [0.26, 0.31] |


## values


| Case | SPA median us | Window us [CI] | SPA/window ratio [CI] |
| --- | --- | --- | --- |
| banded | 35.017 | 61.215 [54.505, 72.032] | 0.57 [0.49, 0.65] |
| blocks | 33.082 | 49.940 [45.898, 51.132] | 0.66 [0.57, 0.76] |
| collision | 140.727 | 65.258 [62.287, 76.395] | 2.16 [1.74, 2.49] |
| hypersparse | 2.851 | 16.454 [13.328, 21.734] | 0.17 [0.13, 0.22] |
| overlap | 390.949 | 697.079 [659.404, 727.210] | 0.56 [0.52, 0.64] |
| wide | 1835.258 | 6835.079 [6621.606, 7275.354] | 0.27 [0.24, 0.30] |


## end-to-end


| Case | SPA median us | Window us [CI] | SPA/window ratio [CI] |
| --- | --- | --- | --- |
| banded | 118.809 | 396.312 [371.709, 425.709] | 0.30 [0.28, 0.42] |
| blocks | 102.355 | 281.646 [266.631, 323.006] | 0.36 [0.31, 0.60] |
| collision | 192.848 | 357.078 [351.239, 404.928] | 0.54 [0.47, 0.57] |
| hypersparse | 33.990 | 22.541 [21.093, 24.906] | 1.51 [1.30, 1.73] |
| overlap | 1728.934 | 17351.547 [17078.060, 17633.477] | 0.10 [0.10, 0.11] |
| wide | 11031.258 | 32166.118 [30499.939, 33921.811] | 0.34 [0.33, 0.37] |


Numeric includes checked dispatch, scratch initialization, index copies and
execution; values omits index copies after binding. End-to-end includes creating
the plan, analysis, allocation, execution and release, excluding result checking.
Compare within one mode. Complete scalar/hash/mixed-hash/heap/window results,
latency intervals, symbolic time and GFLOP/s remain in [summary.csv](summary.csv).

## Findings and regressions

Window numeric improves the collision diagnostic relative to SPA (1.67x median,
95% interval [1.52,2.20]), while reducing scratch from 262,144 to 16,448 bytes.
Its bounded working range is a plausible benefit on this structured stride;
hardware cache/conflict counters were not measured, so the cause is not proved.
Collision end-to-end regresses because the full inspector/executor costs differ.

Wide, overlap, blocks, banded and hypersparse numeric medians regress against
SPA in this run. Fragmented windows add cursor/span scheduling; clustered output
already has intrinsic locality in SPA. The global dimension alone therefore
does not justify window selection. Sparse symbolic multiway merging is also
expensive for many repeated contributions: overlap end-to-end is particularly
poor. Hypersparse end-to-end improves despite slower numeric execution because
the sparse symbolic path avoids dimension-sized dense setup. These are separate
phase tradeoffs, not one universal speedup.

DEFAULT and AUTO policy remain unchanged. Keep this as an explicit experiment.
Cursor-window scratch bounds do not prove lower total process memory: retained
output indices can dominate. Full product materialization is avoided, but every
occupied window still checks each A-row contribution, O(P+Z+sum(F_i*T_i)).
Possible follow-ups include a cached fragment schedule and row-relative window
origins; they require new identities, memory accounting and native evaluation.

## Reproduce and remaining work

Follow [the benchmark methodology](../../../bench/PERFORMANCE.md); build the
same revision with the recorded compiler/flags and run the commands in
[metadata.json](metadata.json) into a fresh directory. Regenerate statistics:

```sh
python3 bench/summarize_suite.py docs/performance/host-2026-11-29/raw.csv \
  --output docs/performance/host-2026-11-29/summary.csv
python3 docs/performance/host-2026-11-29/analyze_evidence.py
```

[raw.csv](raw.csv) retains all samples. Functional RVV/asm tests passed GCC and
Clang cross builds, VLEN 128/256/512 and no-vector fallback; see the
[research validation record](../../research_pass_2026-11-29.md). Generated asm
and intrinsic object disassembly is retained with that record. No native
intrinsics-versus-asm or paired-row SpMM timing is available. QEMU times are not
reported as performance. Representative real matrices, same-hardware competitors,
hardware counters and independent reproduction remain required before a research
novelty or competitiveness claim.
