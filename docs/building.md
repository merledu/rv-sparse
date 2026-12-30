# Builds and validation

The existing Make workflow remains supported. Header dependencies are tracked
and compiler/ISA/tuning flag changes invalidate objects automatically.

```sh
make -j4 test
make -j4 test BUILD_TYPE=debug
make -j4 test OPENMP=1
make -j4 test TARGET_ARCH=riscv
```

CMake provides separate build trees, CTest, installation and sanitizers:

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j4
ctest --test-dir build/release --output-on-failure
cmake -S . -B build/asan -DCMAKE_BUILD_TYPE=Debug -DRVSP_SANITIZERS=ON
cmake --build build/asan -j4
ctest --test-dir build/asan --output-on-failure
```

Use GCC or Clang with a C11 standard library. On Windows, use MSYS2 UCRT GCC
and `-G "MinGW Makefiles"` (with its bin directory on PATH). The standalone
Microsoft C compiler is not currently a supported compiler.

Strict Clang builds preserve all legacy policy helpers. Unused-function
diagnostics are disabled only for those intentionally retained experimental
translation units; modern sources retain the full warning set. Source files
include the required final newline for strict C11 compilation.

```sh
cmake -S . -B build/rvv -DCMAKE_TOOLCHAIN_FILE=cmake/riscv64-linux.cmake \
  -DRVSP_ENABLE_RVV=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/rvv -j4
ctest --test-dir build/rvv --output-on-failure
```

Use a toolchain supporting the standardized `__riscv_*` intrinsics (Clang 17+
or a suitably recent GCC). Modern vector objects are compiled separately for
RV64GCV; dispatch, tests, legacy and scalar sources use RV64GC. LTO is disabled
across this ISA boundary. This keeps the dispatcher/fallback free from compiler
generated V instructions. The old legacy RVV prototypes remain preserved but
are compiled as their portable fallbacks in this mixed-ISA library.

Linux runtime dispatch checks ELF HWCAP and the calling thread's vector policy,
including builds with older headers. Stable constants follow the
[Linux UAPI](https://github.com/torvalds/linux/blob/master/include/uapi/linux/prctl.h).
Denied/unknown policy-query failures disable vector dispatch; EINVAL/ENOSYS
permit HWCAP-based compatibility with kernels/emulators predating the query.
The library never enables vector state on behalf of the
caller. Bare-metal ports must explicitly opt in with `RVSP_ASSUME_RVV` after
establishing their vector-state contract. A globally `-march=rv64gcv` application
can itself execute V instructions before reaching the library: compile the
application baseline for RV64GC if scalar fallback is required.

Functional emulator tests are distinct from native hardware benchmarks.

## Cross-VLEN, fallback and assembly validation

The CMake toolchain uses `tools/qemu_rvv.sh`; change test settings without
recompiling the library:

```sh
RVSP_TEST_VLEN=128 ctest --test-dir build/rvv --output-on-failure
RVSP_TEST_VLEN=256 ctest --test-dir build/rvv --output-on-failure
RVSP_TEST_VLEN=512 ctest --test-dir build/rvv --output-on-failure
RVSP_TEST_VECTOR=false ctest --test-dir build/rvv --output-on-failure
python3 tools/check_rvv_assembly.py build/rvv
```

`RVSP_TEST_SYSROOT` and `QEMU_RISCV64` override emulator paths. For Clang cross
builds pass `-DCMAKE_C_COMPILER=clang
-DCMAKE_C_COMPILER_TARGET=riscv64-linux-gnu`. The assembly check rejects vector
instructions in scalar/dispatcher objects and requires representative indexed,
wide-offset, FMA and reduction instructions in isolated vector objects.

CI covers GCC/Clang, debug sanitizers, release, OpenMP and these functional
RVV configurations with both GCC and Clang cross compilers. Clang's path-sensitive
analyzer checks every core/format translation unit with diagnostics treated as
errors. Run it independently with `python3 tools/static_check.py --compiler clang`.
Allocation fault injection runs on CMake Linux through
GNU ld wrappers for malloc/calloc/realloc. Tested paths include descriptor
analysis, modern/legacy one-shot multiplication, forward/reverse conversions,
and SELL validation, with cleanup checked under ASan/UBSan. Unsupported environments report
SKIP (exit 77). Performance is deliberately outside generic CI.
