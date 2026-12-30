# RV-Sparse 0.2 engineering report

This report records the original implementation/evidence checkpoint. The later
[research pass](research_pass_2026-11-29.md) adds cursor-window SpGEMM,
an explicit asm variant, paired-row SpMM and expanded validation/benchmarks.
Counts and measurements below describe the earlier checkpoint.
The [2026-12-24 validation and workspace pass](platform_readiness_2026-12-24.md)
records partition-local scratch, stronger evidence packaging and current checks.

Development branch: `feat/extensible-sparse-backend`, starting from `60177a5`.
The work delivers tested, additive kernel and API foundations while preserving
the original experimental baselines. Native RVV performance and matched
competitive-library evaluation remain pending; this is not a production or
competitiveness certification.

## A. Repository audit

The original API combined owned/borrowed CSR, one-shot wrappers and an FP32
inspector/executor. Gustavson scalar/indexed/contiguous/adaptive kernels shared
dense markers, sorting and a numeric accumulator. Legacy FP64/INT8 wrappers had
different numerical-zero semantics. The audit identified unchecked CSR entering
hot loops, dense memory tied to B.cols, repeated symbolic work, vector byte-offset
limits, compile-time-only ISA assumptions, stale Make dependencies, serial modern
execution and narrow correctness coverage.

The [initial audit](engineering_audit.md) records the original architecture,
algorithmic causes and successful original native tests before implementation.
Both old and new code are measured with the same later benchmark harness in the
[performance report](performance/host-2026-11-28/report.md).

## B. Implemented improvements

| Area | Complete implemented behavior |
| --- | --- |
| CSR boundary | Basic/canonical validators, empty modern shapes, dtype/shape/capacity checks, index/extent and allocation checks |
| Registry | Immutable SpGEMM metadata and 13 permanent IDs, runtime availability, selected kernel/reason, per-executor workspace contract |
| RVV SpGEMM | Separate VLA hybrid sources/symbols/IDs for LMUL 1/2/4, scalar short rows, O(1) full-row contiguous detection, ei64 fallback |
| Sparse accumulation | Independent FP32 hash, mixed hash, heap and row-local heap/hash executors; reusable FP64 hash |
| Reuse | Complete cached canonical symbolic columns, smaller numeric SPA scratch, touched-entry initialization, empty-product bypass |
| Checked execution | Numeric budget and scratch size/alignment APIs; optional output binding and values-only execution |
| Selection/model | Explicit explainable AUTO, exact intermediate work and output statistics, logical SPA traffic/intensity |
| Parallel execution | OpenMP work-weighted contiguous row cuts, private scratch, reduced-team coalescing, per-worker RVV policy checks |
| Formats | Canonical COO import/duplicate sums, CSC and transpose, rectangular BSR with structural bitmap, SELL-C-sigma and ELL |
| Operations | CSR FP32/FP64 scalar/RVV SpMV and row-major SpMM; scalar FP32 BSR/SELL/ELL SpMV |
| Precision | FP64 reusable plans; INT8 scalar INT64 accumulation and checked INT32 output, preserving historical pruning |
| Tooling | Make dependency/config tracking, CMake install/sanitizers/OpenMP/mixed ISA, GCC/Clang functional CI and static analysis |
| Evidence | Deterministic benchmark generators/signatures, phase boundaries, raw metadata/CSV, block intervals, bounded tuning and conversion amortization |
| Preservation | Append-only catalog, normalized source hashes, regression-required correctness repairs, contributor and agent instructions |

DEFAULT still selects scalar SPA. Existing public matrix/options layouts,
functions, enum values and raw kernel entry points remain available. New status
codes, headers and APIs are additive. Modern kernels keep structural zeros;
historical FP64/INT8 pruning is documented rather than silently harmonized.
See [the API contracts](api_design.md), [formats](formats.md),
[precision](precision.md) and [SpMV/SpMM](sparse_operations.md).

## C. Kernel engineering

### Dense SPA and reusable inspection

For P structural products, Z output entries and N=B.cols, dense numeric work is
O(P+Z) plus scratch initialization, with O(N) scratch. The descriptor now owns
sorted output columns, so repeated compute neither walks symbolic unions nor
sorts output. Dense numeric scratch is 4*max(N,1) bytes for one worker instead
of the original combined marker/sort/accumulator workspace. Initialization
touches at most min(Z,N) entries rather than always sweeping N. P=0 plans bypass
dense symbolic/numeric storage entirely and need one scalar scratch element.

Ordinary compute refreshes output indices, avoiding recycled-pointer lifetime
assumptions. Explicit binding copies them once, then values-only execution trusts
immutable index buffers and checks their identity. This is a distinct documented
API contract, not an invisible fast path. It supports both floating precisions
and all executors. Numeric execution allocates no memory.

### RVV VLA family

The original indexed, contiguous and adaptive algorithms keep IDs 1/2/3. New
IDs 4/5/6 keep one data LMUL each (1/2/4). Every loop advances by the returned VL.
Canonical unique columns prevent conflicting scatter lanes within one B row.
Short contributions use scalar updates; a full contiguous row is proved from
its sorted endpoints in O(1), then uses unit-stride loads/stores and vfmacc.vf.
Other rows use indexed traffic. ei32 handles ordinary FP32 byte offsets;
unsigned widening and ei64 avoid truncating large offsets. The wider path adds
vtype changes and consumes more index registers (EMUL=2/4/8).

This dataflow reduces repeated run classification for fully contiguous spans,
but partially contiguous rows can still favor the original adaptive algorithm.
It does not guarantee fewer dynamic vsetvl instructions or faster execution on
every core. LMUL register pressure, spills and indexed latency need native
counters and measurements. Old raw ei32 entry points keep their bounds; public
dispatch rejects dimensions they cannot address.

RV64GC core/dispatcher objects are isolated from RV64GCV objects and cross-ISA
LTO is disabled. Linux dispatch checks HWCAP and calling-thread vector policy
without executing a vector probe or enabling OS state. Denied queries fail
closed, with documented compatibility handling for older unsupported queries.
Emulation and disassembly validated both compilers and several VLENs. See
[RVV details](rvv_kernels.md) and [build/runtime policy](building.md).

### Hash, heap and row-local alternatives

Sparse symbolic analysis performs a deterministic multiway row union in
O(P log(F+1)) work, where F is maximum A-row fan-in, retaining O(Z+rows) data and
using O(F) merge scratch. It does not allocate a marker indexed by N.

FP32 hash uses int32 keys, power-of-two capacity >=2*maximum output row length,
linear probing and touched-slot clearing. Numeric work is expected O(P+Z),
worst-case O(P*U) under collisions, with 8*capacity bytes scratch. FP64 uses
12*capacity bytes and eight-byte alignment. Mixed hash (ID 12) is a separate
FP32 implementation that avalanches high index bits before bucket masking;
extra multiplies/xor shifts trade ordinary-case cost for fewer structured
collisions. The original hash remains unchanged and selectable.

Heap numeric execution merges (column,A-position) iterators directly into sorted
values in O(P log(F+1)+Z), with 16*max(F,1) scratch bytes and no dense sweep,
probing or numeric sort. Tie ordering preserves per-column contribution order.
The row-local experiment uses heap for fan-in <=4 and hash otherwise, reserving
the maximum selected row scratch instead of both. All are complete scalar
executors with dirty-workspace reuse and reference tests. They are memory/time
tradeoffs, not universally faster kernels. [Algorithm contracts](spgemm_algorithms.md)
describe each implementation, complexity, assumptions and limitations.

### SpMV, SpMM, formats and threads

CSR RVV SpMV uses gather and reduction with safe index widths. CSR RVV SpMM
holds a VL-sized contiguous RHS/output tile in vector registers while traversing
one sparse row, reusing each sparse A value and avoiding repeated output updates.
Scalar and vector datatype templates cover FP32/FP64 without assuming BF16/FP16
support. All public level-2 wrappers validate input; those costs are included
when benchmarking the public APIs.

BSR carries a structural bitmap so padding does not become a stored zero
multiply against NaN/Inf. SELL keeps explicit row permutation/lengths and masked
padding semantics; ELL is an unpermuted one-slice instance. Their current SpMV
executors are scalar baselines. Conversion/storage savings alone do not establish
speedup. Format/vector register blocking remains research work.

OpenMP partitions by P+one unit per row rather than row count alone. Each worker
uses independent scratch and writes disjoint rows; numeric loops have no locks
or allocations. Private regions are rounded to 64-byte strides, and the reported
budget includes all regions. Reduced runtime teams coalesce planned cuts. One
dominant row remains indivisible and symbolic analysis is serial. See
[parallel execution](parallel_execution.md).

## D. Measured performance

The [host evidence](performance/host-2026-11-28/report.md) retains 4,578 validated
samples, environment/binary hashes, median latency, hierarchical 95% intervals,
work/throughput, scratch, symbolic time, conversion/padding and scaling.
Examples from the x86-64 WSL2 host:

* Wide hypersparse scalar numeric: 105.082 to 3.066 us, 34.27x ratio
  [19.85,41.62]; scratch 9,437,184 to 4,194,304 bytes. End-to-end: 4.27x
  [3.79,6.80]. This is a tiny-output synthetic diagnostic.
* Mixed versus original hash on adversarial columns: 367.350 to 170.445 us,
  2.16x [1.63,3.30], same 256 scratch bytes. Mixed hashing regresses on most
  ordinary patterns and does not establish superiority over dense SPA.
* Scalar blocks, one versus four requested threads: 2.83x [2.09,4.11], 70.7%
  median efficiency. Affinity/utilization were uncontrolled and actual team
  counts were not recorded in the CSV; native scaling still needs validation.
* Tiny numeric and blocks end-to-end regress against the original. Other
  compact revision ratios have broad intervals. BSR reduces block storage but
  none of the alternative formats wins median public SpMV in this run.

These results justify preserving options and documenting tradeoffs, not a new
universal default. AUTO stays explicit. No native RVV speedup, real-world suite
competitiveness, hardware bandwidth saturation or external-library comparison
is inferred from these host/emulator measurements.

## E. Validation and remaining limitations

The [validation record](validation/2026-11-28/report.md) retains successful test
outputs: Windows GCC Make; Linux GCC ASan/UBSan, GCC OpenMP and Clang Release;
Clang RVV QEMU at VLEN 128/256/512 and vector disabled; GCC RVV at VLEN 256.
Every Linux CTest configuration passed 25/25. Strict Release builds use -Werror.
Core/format static analysis passed 12 translation units. Assembly checks
inspected 34 scalar and eight vector objects without ISA leakage.

Coverage includes canonicality, empties, random/reference arithmetic, dynamic
range/cancellation, allocation failure/cleanup and growth, overflow, scratch
bounds, unsupported ISA/precision, exact conversions, read-only bound indices
and reduced teams. Public APIs still depend on the caller's array capacities,
immutable analyzed indices and non-overlap/lifetime contracts. No function can
infer arbitrary allocation lengths from raw pointers.

Tested targets are 64-bit hosts/RV64 Linux. Non-Linux RVV, 32-bit configurations,
vendor/draft vector ISAs and native RVV+OpenMP need validation. SpGEMM's built-in
registry is immutable; level-2 dispatch is through dedicated APIs, and external
dynamic registration/user allocators are not implemented. INT32-input compute,
BF16/FP16 arithmetic, SpADD and SDDMM remain future work, without placeholder
claims. The [roadmap](roadmap.md) distinguishes these from delivered behavior.

## F. History, preservation and review

The [commit history](commit_history.md) lists every new commit through the report
checkpoint. The final history-recording commit is identified in delivery;
`git log --reverse 60177a5..HEAD` always includes the complete local history.
Nothing was pushed or merged into main. The branch is ready for owner-controlled
publication and review, not automatic approval.

Every new kernel/variant has a distinct source/symbol/identity. The catalog pins
13 SpGEMM IDs and 34 kernel sources. Existing math kernels were not replaced by
optimizations; regression-tested correctness/build repairs are separate commits
with recorded justifications. The [preservation policy](kernel_extension_policy.md),
[contribution guide](../CONTRIBUTING.md) and root AGENTS.md apply to future work.
Source hashes normalize line endings; this is a review guard, not protection
against deliberately changing both a kernel and the guard.

## G. Next work and platform handoff

First collect native RVV correctness and matched timings for preserved versus
VLA LMUL variants. Record vector configuration, compiler/flags, counters, spills,
frequency, thread placement, raw samples and regressions. Then add representative
medium/large matrices and same-hardware competitor adapters before tuning AUTO.
Parallel symbolic analysis, dominant-row splitting, per-partition sparse scratch,
register-blocked BSR/SELL and precision expansion are the next engineering options.

The [native validation handoff](native_rvv_validation.md) contains reproducible
commands, required returned artifacts, a draft message to Talha and the proposed
draft-PR/review/merge-commit workflow. The message is for the owner to send;
no external message or publication was performed.
