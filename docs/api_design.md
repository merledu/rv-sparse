# Public C API (0.2)

Include `rv_sparse.h` for CSR/SpGEMM, `rv_sparse_formats.h` for conversion and
`rv_sparse_ops.h` for SpMV/SpMM. Existing matrix/options layouts, function names
and algorithm IDs 0..3 are preserved. New APIs and enum values are additive.
The library version string derives from the public version macros.

## CSR, ownership and canonical input

`rvsp_csr_matrix_t` stores int32 rows/cols/nnz, row pointers, column indices,
typed value storage, dtype/format and an ownership flag. Indices and total nnz
are limited to INT32_MAX; dimensions may be zero. An empty matrix still needs
`row_ptr[0]`; col/value pointers may be NULL when nnz=0.

`rvsp_csr_create` borrows caller arrays. `rvsp_csr_validate` checks dimensions,
pointers, row bounds/terminal nnz and column range. It retains its basic
validation meaning. `rvsp_csr_validate_canonical` additionally requires strictly
ascending unique columns. `rvsp_csr_destroy` frees arrays only if owns_data is
nonzero; NULL is accepted. Converters and one-shot multiplication return owned
arrays. Supply a vacant output descriptor; destroy an old owned result first.

SpGEMM/SpMV/SpMM require canonical input. Descriptor analysis validates once;
repeated numeric execution trusts unchanged input patterns. Input value buffers
may change; dimensions, dtype, nnz and indices must match the analysis. Output,
inputs and scratch must not overlap. The library cannot infer array capacities
or detect arbitrary user changes to index contents in an unchecked hot loop.

Modern SpGEMM retains structural zeros, including cancellation. Historical
scalar FP64/INT8 paths prune numerical zeros. See [precision.md](precision.md).

## One-shot SpGEMM

`rvsp_spgemm_csr(A, B, C, options)` computes A*B, allocates C and sets owns_data.
A.cols must equal B.rows. NULL options preserve scalar FP32 defaults.

| Backend | Modern supported precision |
| --- | --- |
| SCALAR / SCALAR_UNROLL4 | FP32 scalar SPA (unroll alias retained); legacy scalar FP64 and INT8->INT32 |
| RVV_INTRINSICS | FP32 indexed SpGEMM in the mixed-ISA library, subject to runtime availability |
| AUTO | Explicit structural selection for FP32; reusable hash for FP64 |
| HASH | FP32 or FP64 reusable hash executor |
| HEAP | FP32 sorted multiway merge |

Set input/output dtypes explicitly for FP64/INT8. Unsupported precision/ISA
requests return an error; legacy scalar fallbacks are not mislabeled vector
execution. Original raw legacy symbols remain available for separate studies.

## Inspector/executor lifecycle

1. `rvsp_spgemm_descr_create(&descr)` creates a scalar-default plan.
2. Before analysis, optionally call `set_algo`, `set_threads` and
   `set_workspace_limit`. OpenMP requests are 1..1024; non-OpenMP builds reject
   more than one. Budgets constrain total numeric scratch, including workers
   and padding, not symbolic construction or retained arrays.
3. `rvsp_spgemm_work_estimation(descr, A, B, &bytes, &nnz)` validates inputs,
   selects the concrete algorithm and retains canonical output indices and row
   work counts. Successful reanalysis replaces the plan and clears binding.
4. Allocate C with matching rows/cols/dtype, row_ptr of rows+1 entries and
   col/value capacity at least nnz. Set C.nnz to capacity before execution.
   Allocate at least bytes of scratch aligned for float/double; malloc suffices.
5. `rvsp_spgemm_compute_checked(descr, A, B, C, workspace, bytes)` checks scratch
   length/alignment, refreshes output indices and writes values without numeric
   allocation. It sets C.nnz to the actual structural count.
6. Reuse with unchanged patterns, or destroy the descriptor with
   `rvsp_spgemm_descr_destroy`. C and scratch remain caller-owned.

The original unsized `rvsp_spgemm_compute` remains supported but necessarily
trusts caller allocation length. Prefer the checked API in new code. Dense
numeric scratch is 4*max(B.cols,1) bytes for one worker, except a P=0 product
needs one scalar element. Hash/heap/row-local queries use exact output/fan-in
bounds. See [algorithm contracts](spgemm_algorithms.md).

A valid reanalysis that later fails allocation/budget leaves the descriptor
unestimated; retry analysis before compute. Failures rejected during initial
argument validation leave the prior plan available. Result size outputs are
only defined on successful estimation. A descriptor and its workspace are not
concurrently reentrant; independent plans/workspaces can run concurrently.

## Values-only execution

`rvsp_spgemm_bind_output(descr, C)` copies structure once and records the row/col
buffer identities. `rvsp_spgemm_compute_values_checked` then updates values
without writing indices. Bound index arrays may be read-only; preserve their
contents and lifetime. Rebind after replacing/recycling buffers, even if an
allocator returns the same address. Values storage may change independently.

`rvsp_spgemm_invalidate_structure` clears binding. Ordinary compute still
refreshes indices; values-only compute requires another bind. New analysis
also clears binding. See the [working example](../examples/spgemm_values_reuse_f32.c).

## Algorithms and introspection

| ID | Algorithm |
| --- | --- |
| 0 | DEFAULT: preserved scalar SPA |
| 1, 2, 3 | Preserved indexed RVV, contiguous, adaptive |
| 4, 5, 6 | VLA hybrid LMUL 1, 2, 4 |
| 7 | Scalar FP32 hash |
| 8 | Scalar FP32 heap merge |
| 9 | Explicit AUTO policy |
| 10 | Scalar FP64 hash |
| 11 | FP32 row-local heap/hash |
| 12 | FP32 mixed-bucket hash experiment |
| 13 | FP32 cursor-window scalar accumulator |
| 14 | FP32 cursor-window RVV intrinsics accumulator |
| 15 | FP32 cursor-window RVV inline-asm accumulator |
| 16 | FP32 row-relative compact-span SPA / preserved heap |

Use `rvsp_spgemm_kernel_count/info`, `kernel_available`,
`rvsp_spgemm_get_selected_kernel` (implementation and reason),
`rvsp_spgemm_get_stats` and `rvsp_spgemm_get_op_counts`. Unavailable kernels
remain queryable. `rvsp_get_hardware_info` reports compiled/usable RVV and OpenMP
capabilities for the calling thread. No probe executes a vector instruction or
changes OS vector policy. Explicit ISA requests fail when unavailable.

Statistics include exact intermediate products, structural nnz, row work
mean/variance, contiguous-row fraction, workspace, logical retained payload and
thread counts. FLOP convention is exactly 2*products. Logical traffic/intensity
is an analytical SPA approximation, not measured DRAM traffic or hash probes.

## Formats and other operations

[formats.md](formats.md) defines COO duplicate handling, CSC/transpose copying,
rectangular BSR structural bitmaps, SELL-C-sigma permutations and ELL padding.
Converters leave outputs unchanged on failure and allocate owned arrays.
[sparse_operations.md](sparse_operations.md) defines checked CSR SpMV/SpMM,
row-major dense strides, FP32/FP64 vector execution and scalar BSR/SELL SpMV.
SpMV/SpMM public calls include input validation; raw math loops are separate.
`rvsp_spmm_csr_rowpair_f32` is a separate FP32 experiment; the operation-scoped
SpMM registry pins `RVSP_SPMM_ALGO_ROWPAIR_F32=1` and its distinct executor.
See [the row-pair contract](spmm_pair.md). Neither it nor the window experiments
replace existing public functions, algorithm identities or DEFAULT/AUTO policy.

## Status codes

| Code | Meaning |
| --- | --- |
| SUCCESS (0) | Complete |
| NULL_POINTER (-1) | Required storage missing |
| INVALID_ARGUMENT (-2) | Invalid dimensions, capacity, alignment, alias or API order |
| INVALID_CSR (-3) | Malformed/noncanonical input |
| UNSUPPORTED_DTYPE (-4) | Precision not implemented for this path |
| UNSUPPORTED_BACKEND (-5) | Algorithm/ISA/threading unavailable |
| ALLOCATION_FAILED (-6) | Allocation refused/failed |
| INDEX_OVERFLOW (-7) | Index or extent arithmetic cannot be represented |
| INSUFFICIENT_WORKSPACE (-8) | Numeric budget or supplied scratch too short |
| NUMERIC_OVERFLOW (-9) | Integer result cannot be represented |

`rvsp_status_to_string` returns descriptions. Floating-point accumulation can
differ in last bits because of FMA/reduction order. INT8 scalar accumulation
uses INT64 and rejects unrepresentable INT32 output. BF16/FP16 and INT32-input
compute are not implemented. Modern reusable-plan output arrays and format
payload allocations use checked extents, including size_t multiplication and
maximum C object bounds where applicable. Tested platforms are 64-bit; this
does not certify every historical raw kernel allocation on 32-bit targets.
