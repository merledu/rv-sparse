# Locality and explicit RVV pass — 2026-11-29

This pass continues the local development branch after `e7614ac` and preserves
every earlier implementation and artifact. The last library-source commit is
`186444a`. No branch, message, PR or paper has been published.

## Delivered implementations

* `eb7ea13`: scalar/RVV cursor-window SpGEMM IDs 13/14. Numeric scratch is bounded
  by a 4096-column local accumulator plus one cursor per A-row entry. Occupied
  output windows skip large coordinate gaps without expanding numerical products.
  [Dataflow, complexity and limitations](window_spgemm.md).
* `258cf67`: wide/clustered-overlap workload controls, stable old input signatures,
  observed thread counts outside timing, and explicit Git checkout provenance.
  [Benchmark changes](benchmark_revision_notes.md).
* `e5d9bd8`: separately selectable RV64GCV inline-asm SpGEMM ID 15. The noinline
  ABI helper keeps unmodelled vector-state changes away from compiler intrinsic
  assumptions, with early-clobber VL and explicit vector/memory clobbers. Its
  schedule uses standard V only; asm is an experiment, not a speedup claim.
* `186444a`: explicit paired-pattern FP32 RVV SpMM, operation-scoped ID 1 and
  append-only metadata/source protection. Two matching rows reuse one RHS vector
  load in independent accumulators. Unmatched rows use the preserved raw helper.
  A checked public API, tests and native benchmark accompany it.
  [Contracts and provenance](spmm_pair.md).

MAGNUS motivated the locality question; this cursor design is not a reproduction
of its full hierarchy. SKL's portable dense-kernel organization motivated the
paired-row experiment, not an imported implementation. No third-party source,
assembly, pseudocode or performance results were copied. Provenance is recorded
in the corresponding design documents. Future paper questions and the evidence
still required are laid out in [research directions](research_directions.md).

DEFAULT and existing AUTO policy are unchanged. Every previous kernel/ID remains
selectable. The catalog now protects 16 SpGEMM IDs, one operation-scoped SpMM ID
and 39 source files. New IDs are not a count of independent mathematical methods:
AUTO is a policy, and the window family has scalar/intrinsics/asm variants.

## Validation record

Local toolchain versions remain GCC 13.3.0, Clang 18.1.3, QEMU 8.2.2, CMake
3.28.3 and Python 3.12.3 on WSL2 Ubuntu; Windows uses MSYS2 UCRT GCC 16.2.0.
Release CMake configurations use -Werror. Debug GCC uses ASan/UBSan and leak
detection. Logs are normalized only for terminal blank lines and stored as text.

| Configuration | Result |
| --- | --- |
| GCC ASan/UBSan | [28/28 passed](validation/2026-11-29/gcc-asan.txt) |
| GCC OpenMP | [28/28 passed](validation/2026-11-29/gcc-openmp.txt) |
| Clang Release | [28/28 passed](validation/2026-11-29/clang-release.txt) |
| Clang RVV VLEN128 | [28/28 passed](validation/2026-11-29/clang-rvv-128.txt) |
| Clang RVV VLEN256 | [28/28 passed](validation/2026-11-29/clang-rvv-256.txt) |
| Clang RVV VLEN512 | [28/28 passed](validation/2026-11-29/clang-rvv-512.txt) |
| Clang library, vector disabled | [28/28 passed](validation/2026-11-29/clang-rvv-disabled.txt) |
| GCC RVV VLEN256 | [28/28 passed](validation/2026-11-29/gcc-rvv-256.txt) |
| Windows Make | [All runnable tests passed](validation/2026-11-29/windows-make.txt); Linux-only allocation wrappers skip |
| Clang static analysis | [13 core/format units passed](validation/2026-11-29/static-analysis.txt) |

The assembly checker inspected 36 scalar and 11 vector objects in both cross
builds, found no vector leakage into the scalar/core dispatcher, and verified
the distinct explicit-asm helper and its local-offset instructions. Allocation,
randomized reference, numerical stress, read-only bound output and threading
suites exercise the new SpGEMM entries. Window tests add high global contiguous
indices as well as gather/tails/cancellation and scratch canaries. Pair tests
cover mismatch, empty/odd rows, padding, NaNs, strides and overflow.
`OMP_THREAD_LIMIT=2` passed both the window and general partition tests.

These are functional emulation checks, not native vector performance. The RVV
cross builds are serial; OpenMP correctness was checked on x86. Generic CI is
configured, but remote CI has not run as part of this local pass.

## Native handoff and limits

The [retained x86 locality measurements](performance/host-2026-11-29/report.md)
contain 1,890 validated samples, including negative results. Window numeric
improved the structured collision diagnostic by 1.67x [1.52,2.20] relative to
SPA, with 16,448 versus 262,144 scratch bytes, but regressed on other cases.
This does not establish native RVV performance. Compare the generated
[Clang asm](validation/2026-11-29/window-asm-clang.txt),
[GCC asm](validation/2026-11-29/window-asm-gcc.txt),
[Clang intrinsics](validation/2026-11-29/window-intrinsics-clang.txt) and
[paired-row code](validation/2026-11-29/spmm-pair-clang.txt) without treating
static instructions as latency measurements.

Build with the existing mixed-ISA instructions in [building.md](building.md).
Add `window`, `window-rvv` and `window-asm` to the native SpGEMM runner. Compare
the optional `rvsp_rowpair_bench` CMake target with `--variant scalar`, `rvv` and
`rowpair`, both `--pattern paired` and `mixed`, and several RHS widths. Save its
binary hash, compiler flags and raw output with the platform metadata.

Intrinsic versus asm latency, cache misses, load reuse, spills and native
multithreaded RVV remain unmeasured. No selection heuristic was changed based on
host-only evidence. See the [platform handoff](native_rvv_validation.md) and
[remaining roadmap](roadmap.md). Medium/large real matrices, matched competitors
and prior-art review are needed before claiming competitiveness or novelty.
