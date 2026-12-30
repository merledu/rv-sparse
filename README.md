# rv-sparse

Research-oriented sparse linear algebra for scalar hosts and RV64GCV. The
library provides reusable CSR SpGEMM plans, independent accumulation algorithms,
vector-length-agnostic kernels, sparse conversions, SpMV/SpMM and reproducible
performance tools. Version 0.2 preserves the original public interfaces and
algorithm IDs while adding explicit extensions.

## Implemented capabilities

| Area | Support |
| --- | --- |
| SpGEMM FP32 | Preserved scalar/indexed/contiguous/adaptive kernels; new VLA LMUL 1/2/4, hash, mixed hash, heap and row-local accumulation |
| SpGEMM FP64 | Reusable scalar hash; preserved legacy scalar one-shot path |
| Repeated execution | Cached symbolic structure, checked scratch, optional bound values-only output |
| Dispatch | 17 stable SpGEMM IDs including explicit AUTO, operation-scoped SpMM registry, queryable selection/reason and structural statistics |
| Parallelism | Optional OpenMP, work-based row cuts, private scratch, reduced-team correctness |
| Formats | CSR, COO import, CSC/transpose, rectangular BSR, SELL-C-sigma and ELL |
| SpMV/SpMM | CSR FP32/FP64 scalar and RVV; scalar FP32 BSR and SELL/ELL SpMV |
| Locality experiments | Scalar/RVV/inline-asm window SpGEMM; explicit paired-pattern FP32 RVV SpMM |
| INT8 | Preserved scalar one-shot, INT64 accumulation with checked INT32 output |
| Validation | Scalar/dense references, dynamic-range error bounds, allocation failures, sanitizers, cross-VLEN and no-vector fallback |

DEFAULT remains scalar SPA. AUTO is an explicit research policy; manual
selection keeps every baseline available. Native RVV performance and external
same-hardware competitor evaluation remain required before a competitiveness
claim. See the [engineering report](docs/engineering_report.md),
[performance evidence](docs/performance/host-2026-11-28/report.md) and
[remaining roadmap](docs/roadmap.md).

## Build and test

```sh
make -j4 test
make -j4 test OPENMP=1
make -j4 test TARGET_ARCH=riscv
make bench
```

Or use isolated CMake trees:

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j4
ctest --test-dir build/release --output-on-failure
```

GCC and Clang are supported. See [building.md](docs/building.md) for Windows
MSYS2, sanitizers, cross compilation, runtime vector-state detection, VLEN
128/256/512, disabled-vector testing and assembly checks. Modern vector objects
are isolated from the RV64GC dispatcher/scalar fallback.

## Use

Include `rv_sparse.h` and link `librvsparse.a` (plus the platform math library,
OpenMP when enabled). Canonical CSR has sorted unique columns in every row.
COO import can canonicalize unsorted coordinates and sum duplicates.

```c
rvsp_csr_matrix_t C = {0};
rvsp_spgemm_options_t options = {
    .backend = RVSP_BACKEND_AUTO,
    .input_dtype = RVSP_DTYPE_FP32,
    .output_dtype = RVSP_DTYPE_FP32,
};
rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &C, &options);
if (status == RVSP_SUCCESS) {
    /* use C */
    rvsp_csr_destroy(&C);
}
```

For repeated values on one sparsity pattern, use the inspector/executor API.
The [values-only example](examples/spgemm_values_reuse_f32.c) binds indices once
and changes A's values without repeating analysis or index copies.

## Documentation and experiments

* [Public API and contracts](docs/api_design.md)
* [SpGEMM algorithms/workspace](docs/spgemm_algorithms.md), [RVV engineering](docs/rvv_kernels.md)
* [Cursor-window and inline asm](docs/window_spgemm.md), [paired-row SpMM](docs/spmm_pair.md), [research experiments](docs/research_directions.md)
* [Registry and performance model](docs/dispatch.md), [OpenMP execution](docs/parallel_execution.md)
* [Formats/conversion](docs/formats.md), [precision](docs/precision.md), [SpMV/SpMM](docs/sparse_operations.md)
* [Portable benchmark, confidence intervals, tuning and conversion costs](bench/PERFORMANCE.md)
* [Review workflow and native RVV validation handoff](docs/native_rvv_validation.md)
* [X60 operator runbook](docs/x60_operator_runbook.md), [open PR review and integration inventory](docs/pr_review_2026-12-30.md)
* [Profile-driven platform checks and benchmarks](docs/platform_benchmarks.md), [read-only platform inventory](docs/platform_info.md)
* [Current validation and workspace results](docs/platform_readiness_2026-12-24.md), [earlier platform-kit checkpoint](docs/platform_readiness_2026-12-10.md)
* [Compact-span / heap candidate](docs/span_heap.md)
* [Original raw-kernel/Matrix Market benchmark](bench/README.md)
* [Audit](docs/engineering_audit.md), [commit history](docs/commit_history.md)

## Adding a kernel without replacing one

Read [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) and the
[kernel preservation policy](docs/kernel_extension_policy.md). Add a new source,
symbol, explicit ID and registry entry. `kernels/catalog.json` protects existing
identities and source hashes. After testing an additive implementation, run
`python3 tools/check_kernels.py --extend`; CI rejects accidental replacement,
removal or ID reuse. Correctness fixes require a regression and recorded reason.

## License

GPL-3.0-only. See [LICENSE](LICENSE).

### Project by **Talha Ahmed** ([@talha-ahmed-1](https://github.com/talha-ahmed-1)) and mentees
**[C. Ramirez]** ([@crissmath](https://github.com/crissmath)),
**[Ayokunle Amodu]** ([@ayokunle321](https://github.com/ayokunle321)),
**[Hamza Mateen]** ([@HamzaMateen](https://github.com/HamzaMateen)) under the
[Linux Foundation Mentorship Program](https://mentorship.lfx.linuxfoundation.org/),
sponsored by [**RISC-V International**](https://riscv.org/).

Hardware evaluation was conducted on RISC-V development boards provided by
**[Cloud-V](https://cloud-v.co)** and the **DC-ROMA II** laptop provided by
**[DeepComputing](https://deepcomputing.io)**.
