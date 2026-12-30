# Validation and workspace improvement — 2026-12-24

Implementation checkpoint: `e747ba028c2214e8e1d6dc52fccaa8e6ad981125`.
This pass improves the reusable executor and the X60 benchmark handoff. All
17 SpGEMM identities, the operation-scoped SpMM identity and 40 protected kernel
sources are preserved. Public struct layouts and existing functions stay stable.
DEFAULT and the AUTO selection thresholds retain their previous policies.
Native X60 measurements remain the required next step before performance claims
or approval to merge. No branch, PR or message has been published.

## Changes and practical effects

* `f38b6ed`: each planned row partition gets its own scratch capacity/offset.
  Sparse algorithms size their preserved workspace contract only for those
  rows. Empty partitions reserve nothing; an empty product needs one scalar
  element. Smaller OpenMP teams process their assigned partitions using the
  corresponding regions. Numeric execution adds no allocation.
* `14ac8f6`: additive `occupancy` benchmark, required scratch/growth in scaling
  summaries, and expanded X60/generic profiles. X60's scaling grid includes
  hash and heap and stays below the configured 64-combination limit.
* `1e947df`: offline result verification without extracting/executing files;
  checksums, membership, source/profile consistency, completed checks and
  malformed/truncated archive cases have regression coverage.
* `e747ba0`: one-/two-thread runtime-limit checks in the native runner, canonical
  archive paths, checksums for nested manifest files, automatic post-packaging
  verification and exclusive archive checksum sidecars.

The inspector adds one allocation and two size_t fields per partition. On tested
64-bit targets that is 16 retained bytes per partition. Uniform capacities may
give no scratch saving. Reduced teams initialize regions independently. These
changes improve required memory, without establishing lower latency or peak RSS.
See [parallel execution](parallel_execution.md) for ownership and sizing details.

## Measured required scratch

The `occupancy` fixture has 256 output rows, 131072 products and 30720 structural
outputs. Every row has 512 products; only the first eighth has 512 distinct
columns, while other rows have 64. Comparison used the former `15d7a56` library
and the current library with the **same current harness**, GCC 13.3.0, Release
`-O3 -DNDEBUG -fopenmp`, fixed seed 42 and identical input signatures. Each
configuration has two process blocks and two samples: **224 correct samples**.

| FP32 hash requested threads | Former required bytes | Current required bytes | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 8192 | 8192 | 0% |
| 2 | 16384 | 9216 | 43.75% |
| 4 | 32768 | 11264 | 65.625% |
| 8 | 65536 | 15360 | 76.5625% |

Mixed hash and row-auto have the same scratch counts on this fixture. Span-heap
falls from 8192 to 2816 bytes at four workers and 16384 to 3840 at eight.
SPA, heap and window scratch are unchanged here, as their relevant per-partition
maxima are uniform. A separate FP64 regression requires 16896 rather than 49152
bytes at four workers. All are caller scratch counts, including padding.

Retained evidence: [raw samples](validation/2026-12-24/workspace/raw.csv),
[storage comparison](validation/2026-12-24/workspace/workspace.csv),
[compiler/source/binary hashes](validation/2026-12-24/workspace/metadata.json),
and per-team metadata in that directory. The CSV bytes are preserved by scoped
Git attributes. Recorded times are diagnostic; this audit establishes storage
counts only. Frequency was uncontrolled and these synthetic cases do not
establish native RVV speedups or competitiveness.

To reproduce, build `15d7a56` and the current library separately with matching
Release/OpenMP flags, compile the current `bench/spgemm_bench.c` against each
library's headers/archive, and use `bench/run_suite.py` with both labeled
binaries, `--cases occupancy`, the seven recorded algorithms, `--modes numeric`,
`--runs 2 --blocks 2 --batch 2 --warmup 1`, and each `--threads 1/2/4/8` separately.
The metadata records complete invocations and environment.

## Verification retained in this checkpoint

| Configuration | Result |
| --- | --- |
| GCC Release OpenMP | [35/35](validation/2026-12-24/gcc-openmp.txt) |
| GCC Debug ASan/UBSan, leak detection | [35/35](validation/2026-12-24/gcc-asan.txt) |
| Clang Release | [35/35](validation/2026-12-24/clang-release.txt) |
| Clang RVV, QEMU VLEN 128 | [35/35](validation/2026-12-24/clang-rvv-128.txt) |
| Clang RVV, QEMU VLEN 256 | [35/35](validation/2026-12-24/clang-rvv-256.txt) |
| Clang RVV, QEMU VLEN 512 | [35/35](validation/2026-12-24/clang-rvv-512.txt) |
| Clang mixed-ISA library, V disabled | [35/35](validation/2026-12-24/clang-rvv-disabled.txt) |
| GCC RVV, QEMU VLEN 256 | [35/35](validation/2026-12-24/gcc-rvv-256.txt) |
| RVV disabled build, global `-march=rv64gcv`, V disabled | [35/35](validation/2026-12-24/riscv-scalar-no-vector.txt) |
| GCC ASan/UBSan with OpenMP | [4 focused checks](validation/2026-12-24/gcc-asan-openmp.txt), plus constrained-team execution |
| Windows GCC 16.2 / Make / OpenMP | [All runnable C checks passed](validation/2026-12-24/windows-make.txt); Linux allocation wrapping skipped |
| Clang path-sensitive analysis | [13 core/format units](validation/2026-12-24/static-analysis.txt) |
| ISA isolation | [37 scalar / 11 vector objects](validation/2026-12-24/isa-isolation.txt) |

The new partition regression covers exact FP32/FP64 budgets, dirty scratch,
canaries, repeated/bound values, failed-analysis retry, empty partitions and
nested/constrained teams. Existing numerical/allocator/preservation tests pass.
All **31 Python unit checks** pass on Windows and through the Linux CTest runs.
[Explicit vector-width queries](validation/2026-12-24/vector-widths.json) assert
128/256/512 and null with V disabled; emulator timings have no performance role.

The generic Linux profile completed `--mode all --quick --threads 1 2 --jobs 2`,
including [35 correctness checks](validation/2026-12-24/profile-correctness.txt),
[one-thread](validation/2026-12-24/profile-serial-team.txt) and
[two-thread](validation/2026-12-24/profile-reduced-teams.txt) runtime limits,
all benchmark phases and automatic archive verification. The retained
[bundle verification](validation/2026-12-24/profile-bundle.json) records its
archive checksum. Full local evidence is
`build/platform-kit-improved-2026-12-24.tar.gz` with an adjacent `.sha256`.
This is a workflow smoke check and supplies no new performance claim.

Windows and Linux independently report the same normalized source fingerprint:
`bef17245277a1c5eb594d1437ad2f789ad7179c823753d0e1b621a013257be12`.
The following documentation checkpoint changes no fingerprinted implementation
inputs. A Git source export embeds its exact closing revision in SOURCE_REVISION.

## X60 handoff

From the extracted source or checkout on the board:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-check-02 --mode check
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-full-02 --mode all
python3 tools/verify_platform_bundle.py build/x60-full-02.tar.gz
```

Choose fresh output names. Return `build/x60-full-02.tar.gz` and its `.sha256`
sidecar. Use a failure bundle for diagnosis when needed. The X60 profile still
uses common RV64GCV, logical-thread places and 1/2/4/8 teams; vendor `ime` is not
enabled and VLEN is queried after correctness. Further platforms get a separate
profile; contributions preserve existing kernels and IDs. See the
[platform guide](platform_benchmarks.md), [Talha draft and review workflow](native_rvv_validation.md)
and [remaining research work](roadmap.md).
