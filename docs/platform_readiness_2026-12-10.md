# Platform kit readiness — 2026-12-10

Prepared library/profile checkpoint: `284f464`. Delivery adds the validation
record/history and a source-fingerprint ordering correction described below.
The X60 profile uses the user's supplied data. No native X60 execution or
performance result has been obtained locally, and nothing has been pushed.

## Delivered work

* `5182d32`: new explicit compact-span/heap SpGEMM ID 16, exact pattern-dependent
  scratch query, high-index/boundary/dirty-workspace/binding tests. The later kit
  commit extends nonfinite/mixed-path coverage. [Design](span_heap.md).
* `41be130`: source-archive revision metadata, optional metadata-command failures,
  and tests preventing an enclosing checkout from mislabeling an export.
* `b5b6816`: bounded read-only machine/source inventory, including common/varying
  advertised ISA extensions and normalized source fingerprint.
* `284f464`: native X60 and generic Linux profiles, correctness-gated workflow,
  before/after integrity checks, observed-team-aware scaling, format/SpMM jobs,
  input signatures, generated disassembly and result/failure archives.

The kit preserves 17 SpGEMM IDs, one operation-scoped SpMM ID and 40 protected
kernel source files. Existing methods, defaults and AUTO policy are unchanged.
SpMM preservation tests permit additive entries while pinning the old identity.

## Local verification

| Configuration | Retained result |
| --- | --- |
| GCC Debug ASan/UBSan | [32/32 passed](validation/2026-12-10/gcc-asan.txt) |
| GCC Release OpenMP | [32/32 passed](validation/2026-12-10/gcc-openmp.txt) |
| Clang Release | [32/32 passed](validation/2026-12-10/clang-release.txt) |
| Clang RVV QEMU VLEN128 | [32/32 passed](validation/2026-12-10/clang-rvv-128.txt) |
| Clang RVV QEMU VLEN256 | [32/32 passed](validation/2026-12-10/clang-rvv-256.txt) |
| Clang RVV QEMU VLEN512 | [32/32 passed](validation/2026-12-10/clang-rvv-512.txt) |
| Clang library, V disabled | [32/32 passed](validation/2026-12-10/clang-rvv-disabled.txt) |
| GCC RVV QEMU VLEN256 | [32/32 passed](validation/2026-12-10/gcc-rvv-256.txt) |
| RISC-V scalar-only, global -march=rv64gcv, V disabled | [32/32 passed](validation/2026-12-10/riscv-scalar-no-vector.txt); target baseline overrides compiler-wide V |
| Windows Make | [All runnable C tests passed](validation/2026-12-10/windows-make.txt) |
| Clang path-sensitive analysis | [13 core/format units passed](validation/2026-12-10/static-analysis.txt) |

Toolchains used here: WSL2 Ubuntu GCC 13.3, Clang 18.1.3, QEMU 8.2.2,
CMake 3.28.3, Python 3.12.3; Windows MSYS2 UCRT GCC 16.2. Release validation
trees use -Werror; the profile runner itself preserves ordinary warnings for
portability. Initial Python discovery passed 24 tests, including schema rejection,
metadata failures, revision precedence, no-action plan, failure packaging and
blocking all timings after failed correctness. RISC-V assembly inspection
counted 37 scalar and 11 vector objects without vector leakage into the core.
The final fingerprint regression brings Python discovery to 25 passing tests;
the affected inventory/runner CTest entries were rerun after that correction.

The guarded CLI width query returned 128/256/512 as configured under QEMU and
null with V disabled. It measures the calling thread's width, not availability
or uniformity across every hart. No emulator timing is reported as performance.

## Workflow and transport tests

The actual generic Linux scalar `--mode all --quick --threads 1 2 --jobs 2`
workflow completed successfully: [32 checks](validation/2026-12-10/profile-checks.txt),
SpGEMM phases, thread grid, formats and rowpair cases. Vector rowpair variants
were explicitly skipped on the host. It produced a result archive excluding
build products, with command logs, raw samples, summaries, fingerprints and
file checksums. Quick timings are workflow smoke data, not performance evidence.
The test ran before the source checkpoint was committed, with dirty-state
provenance retained; its library/profile inputs match delivery, with the later
fingerprint utility correction documented below.

A Git source archive of `284f464` was extracted into a new directory without
its own `.git`. Its own runner built/tests natively in check mode and passed
[32/32](validation/2026-12-10/source-archive-checks.txt). Inventory correctly
reported `archive_export`, with source revision
`284f464485301bcc858beb5b42190d3e4e2ef7a2` and normalized source fingerprint
`655c0d4a8d5351d1b58ea11b00668ea536762032111a50286475690b623b87df`.
The final source archive uses its own expanded delivery revision. A final
transport verification found that WindowsPath and PosixPath use different sort
orders. Source hashing now explicitly sorts POSIX relative names, with a
mixed-case/CRLF regression tested on both systems. This changes the utility/test
source fingerprint; it does not change the library/profile inputs. Final
delivery verification compares that corrected fingerprint across both hosts.
Windows and Linux now both report
`eaad890d284b8bcc6a3ff3f6e924210d22833edfb784517ef51366b35f377a5e`.

## Handoff

Use [the native profile guide](platform_benchmarks.md). First run X60 check mode,
then quick workflow validation, then a full campaign using new output names.
Return the result `.tar.gz`, including failures if any. Source transport requires
no remote push: the prepared source archive includes exact `SOURCE_REVISION`.
The [profile template](../platforms/README.md) explains adding another machine.

Native GCC 14.2 / Clang 20.1.2 compatibility, actual X60 VLEN, vector worker policy,
frequency/thermal behavior and performance remain for the board to establish.
Clang OpenMP and optional native sanitizers depend on installed runtimes; the
kit logs missing dependencies without installing or silently substituting them.
