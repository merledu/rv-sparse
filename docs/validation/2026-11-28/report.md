# Local validation — 2026-11-28

Functional source revision: `6af73ce` (last functional changes `51683b1` and
`42e0417`). Later commits retain evidence and documentation. Tests ran locally;
the committed GitHub Actions workflow has not been run on the remote service.

## Environments and results

| Configuration | Compiler/settings | Result / retained output |
| --- | --- | --- |
| Windows x86-64 MSYS2 UCRT | GCC 16.2.0, Make Release, `-O3 -flto -march=native` | [All runnable C tests passed](windows-make.txt); Linux-only allocation wrapper test skips |
| WSL2 Ubuntu 24.04 x86-64 | GCC 13.3.0, CMake Debug, ASan+UBSan, leak detection | [25/25 passed](gcc-asan.txt) |
| WSL2 x86-64 OpenMP | GCC 13.3.0, CMake Release, `-Werror`, OpenMP | [25/25 passed](gcc-openmp.txt); constrained-team tests also passed |
| WSL2 x86-64 Clang | Clang 18.1.3, CMake Release, `-Werror` | [25/25 passed](clang-release.txt) |
| RV64GC/GCV mixed-ISA, QEMU VLEN=128 | Clang 18.1.3, Release, `-Werror` | [25/25 passed](clang-rvv-128.txt) |
| RV64GC/GCV mixed-ISA, QEMU VLEN=256 | Clang 18.1.3, Release, `-Werror` | [25/25 passed](clang-rvv-256.txt) |
| RV64GC/GCV mixed-ISA, QEMU VLEN=512 | Clang 18.1.3, Release, `-Werror` | [25/25 passed](clang-rvv-512.txt) |
| RV64GC/GCV library, QEMU vector disabled | Clang 18.1.3, Release, `-Werror` | [25/25 passed](clang-rvv-disabled.txt); vector strategies explicitly unavailable |
| RV64GC/GCV mixed-ISA, QEMU VLEN=256 | GCC RISC-V cross 13.3.0, Release, `-Werror` | [25/25 passed](gcc-rvv-256.txt) |

Linux tools: CMake 3.28.3, Python 3.12.3, QEMU user 8.2.2, Linux
6.6.114.1-microsoft-standard-WSL2, glibc 2.39. Cross tests use the RISC-V Linux
sysroot and ratified V 1.0 emulation with ELEN=64. Unavailable vector strategies
are skipped inside host reference suites; 25 passing CTest entries do not imply
that an unavailable ISA executed. Emulator timings are not hardware performance.

## Additional checks

* `python3 tools/static_check.py --compiler clang-18`: all 12 core/format
  translation units passed Clang path-sensitive analysis with analyzer warnings
  treated as errors. This is a scalar-host analysis, not proof of every path.
* `python3 tools/check_rvv_assembly.py build/cross-vlen` and the GCC build:
  34 scalar objects and eight vector objects inspected; no V instructions in
  scalar/dispatcher objects. Expected vsetvli, FMA, ei32/ei64 indexed traffic
  and vector reduction instructions are present in the vector objects.
* Zig 0.17.1's bundled LLVM also cross-compiled the new VLA/level-2 sources;
  assembly inspection is documented in [RVV engineering](../../rvv_kernels.md).
* `OMP_THREAD_LIMIT=2 build/linux-openmp/test_parallel` and
  `OMP_DYNAMIC=TRUE build/linux-openmp/test_parallel`: both passed, confirming
  planned row partitions are coalesced correctly for reduced teams.
* `python3 tools/check_kernels.py`: 13 stable SpGEMM IDs and 34 protected
  `.c/.inc` sources. Preservation tests reject removal/repointing/replacement.
* All 4,578 retained benchmark samples passed structure/value validation;
  see [the host report](../../performance/host-2026-11-28/report.md). Performance
  validation is separate from the unit/functional test counts above.

## What the suites exercise

The 20 C test executables cover basic versus canonical CSR validation, zero
dimensions/empty rows, NULL empty arrays, aliases/capacity checks, descriptor
state transitions, deterministic hand references and randomized dense-reference
SpGEMM, long rows and vector tails, index/extent overflow, FP32/FP64 plans,
checked INT8 output, unsupported backend/precision requests and denied vector
policy queries. Hash tests include adversarial regular strides.

Workspace tests cover budgets, size/alignment checks, dirty reuse and canaries.
GNU linker fault injection fails malloc/calloc/realloc at each allocation in
modern/legacy one-shot multiplication, symbolic growth, descriptor analysis,
forward/reverse conversion and SELL validation. ASan/UBSan checks cleanup and
indexing. The tests do not prove freedom from every possible memory error.

Converters check exact CSR round trips, rectangular block edges, explicit
zeros, COO duplicates, row permutation/padding and failure ownership. SpMV/SpMM
tests include FP32/FP64, multiple right-hand sides and nontrivial dense strides.
Numerical stress uses long-double sums and error bounds scaled by absolute
products and accumulation length, including dynamic range and cancellation.
It does not certify arbitrary denormal/rounding-mode configurations.

Bound-output tests make index pages read-only with Linux mprotect, exercise
every available algorithm, change only values, replace output buffers and
invalidate/reanalyze plans. Thread tests compare skewed row work against serial
results with private scratch. The two benchmark smoke tests and three Python
checks bring the Linux CTest total to 25.

## Reproduce and extend

See [building.md](../../building.md) for complete native/cross configuration
commands and [native_rvv_validation.md](../../native_rvv_validation.md) for the
board handoff. Debug GCC uses `RVSP_SANITIZERS=ON` and
`ASAN_OPTIONS=detect_leaks=1`; Release GCC/Clang use `CMAKE_C_FLAGS=-Werror`.
RVV uses `cmake/riscv64-linux.cmake`, `RVSP_ENABLE_RVV=ON` and separate vector
objects. Set `RVSP_TEST_VLEN=128/256/512` or `RVSP_TEST_VECTOR=false` for CTest.

Native RISC-V hardware, 32-bit targets, non-Linux RVV OSes, vendor/draft RVV
extensions and remote CI remain unvalidated. Native OpenMP plus RVV is designed
to check each worker's vector permission but still requires board validation;
the local RVV cross builds are serial, while OpenMP was tested on x86-64.
No external competitor, peak-RSS or hardware-counter certification is claimed.
