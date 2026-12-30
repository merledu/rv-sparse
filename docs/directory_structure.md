# Repository layout

`include/` is the public C surface; `src/` is private implementation.

```text
include/
  rv_sparse.h                 CSR, SpGEMM plans, registry queries
  rv_sparse_types.h           stable types and explicit algorithm IDs
  rv_sparse_formats.h         COO/CSC/BSR/SELL/ELL conversion
  rv_sparse_ops.h             SpMV/SpMM
src/
  core/                       lifecycle, validation, registry, workspace,
                              hardware policy, inspector/executor, dispatch
  formats/                    canonicalization and format conversion
  kernels/
    spgemm/                   independent accumulation kernels, symbolic union
      legacy/                 preserved historical research prototypes
    level2/                   scalar and isolated RVV SpMV/SpMM templates
kernels/catalog.json          immutable identities and protected source hashes
bench/
  spgemm_bench.c              portable numeric/values/end-to-end harness
  formats_bench.c             conversion, payload, padding and checked SpMV
  run_suite.py                randomized blocks and metadata
  summarize_suite.py          work-checked bootstrap summaries
  tune.py                     bounded algorithm/LMUL/thread candidate search
  run_formats.py              conversion amortization summaries
  bench.c, run_bench.sh       preserved raw-kernel/Matrix Market framework
  results/                    ignored local experimental output
cmake/riscv64-linux.cmake      cross toolchain and configurable QEMU wrapper
tools/
  check_kernels.py            enforce additive kernel contributions
  check_rvv_assembly.py       inspect scalar/vector ISA isolation
  static_check.py             Clang path-sensitive core/format analysis
  qemu_rvv.sh                 VLEN and vector-availability test adapter
  include/, src/              existing matrix generation/loading tools
tests/                        C correctness/resource/precision suites and Python checks
examples/                     one-shot, descriptor and bound values-only usage
docs/                         architecture, contracts, audit, evidence and roadmap
  performance/                retained raw samples, metadata and reproducible reports
  validation/                 local test records and platform limitations
  native_rvv_validation.md    review workflow, board commands and maintainer handoff
.github/workflows/ci.yml       native, sanitizer, OpenMP and functional RVV jobs
```

Make outputs go to `obj/`, `lib/`, `bin/`; isolated CMake trees use `build/`.
These are ignored. Published evidence belongs under `docs/performance/` with
raw data, metadata and a report. Kernel additions must append to the catalog;
see `AGENTS.md` and `docs/kernel_extension_policy.md`.
