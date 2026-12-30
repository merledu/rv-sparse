# Review and native RVV validation handoff

For the supplied SpacemiT X60 data, use the ready
[profile-driven kit](platform_benchmarks.md). It retains this protocol while
automating native checks, width capture, separate timing phases and result
packaging. It also provides a template for adding another platform.
For our own board session, follow the [operator runbook](x60_operator_runbook.md).
The [2026-12-30 open PR review](pr_review_2026-12-30.md) records related changes,
source heads, static findings and integration decisions still requiring checks.

## Integration workflow

Keep the development branch `feat/extensible-sparse-backend`. Publish it only
when the owner authorizes publication, then open a draft PR targeting `main`.
Review the audit, API contracts, preserved kernel catalog and local validation
before evaluating native performance. Attach platform results to the same PR;
record failures and regressions alongside improvements. Move the PR out of draft
after review and required checks, then use a **merge commit** after approval.
This preserves the individual engineering commits. Squashing would discard that
granularity; a direct merge into `main` would bypass the proposed review step.

The commits are grouped by feature so reviewers can follow dependencies. If
maintainers prefer smaller PRs, split at coherent dependency boundaries in new
review branches, retaining this original research branch and its history.
Do not rewrite or replace the preserved baseline kernels to simplify a PR.

## Required platform

Native RV64 Linux with the ratified V extension, usable vector state, a C11
compiler supporting standardized RVV intrinsics, CMake, Python 3 and optional
OpenMP. GCC 13.3 and Clang 18.1.3 passed cross compilation and functional QEMU
tests locally; this does not certify a particular board or vendor toolchain.
Old draft vector ISAs require separate support and must not be reported as V 1.0.

Record CPU/board, core topology, VLEN/ELEN when known, caches, memory, OS/kernel,
compiler, frequency policy, affinity and thread settings. State whether execution
is bare metal, virtualized or emulated. QEMU results belong to correctness only.

## Native build and correctness

Run these commands **on the RISC-V machine**, without the cross toolchain file
or an emulator. Keep complete build/test logs and `compile_commands.json`.

```sh
mkdir -p build/native-evidence
git rev-parse HEAD > build/native-evidence/revision.txt
git status --porcelain > build/native-evidence/working-tree.txt
uname -a > build/native-evidence/uname.txt
lscpu > build/native-evidence/lscpu.txt
cat /proc/cpuinfo > build/native-evidence/cpuinfo.txt
gcc --version > build/native-evidence/compiler.txt
cmake -S . -B build/native-rvv -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_BUILD_TYPE=Release -DRVSP_ENABLE_RVV=ON -DRVSP_OPENMP=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build/native-rvv -j4 > build/native-evidence/build.txt 2>&1
ctest --test-dir build/native-rvv --output-on-failure \
  > build/native-evidence/tests.txt 2>&1
OMP_THREAD_LIMIT=2 build/native-rvv/test_parallel
OMP_DYNAMIC=TRUE build/native-rvv/test_parallel
OMP_THREAD_LIMIT=1 build/native-rvv/test_partition_workspace
OMP_THREAD_LIMIT=2 build/native-rvv/test_partition_workspace
python3 tools/check_kernels.py
python3 tools/check_rvv_assembly.py build/native-rvv --objdump objdump
build/native-rvv/rvsp_bench --capabilities
```

Check each exit status before continuing. Capabilities must report
`rvv_compiled: 1` and `rvv_usable: 1` for a vector performance comparison.
If not, save the output and investigate hardware/OS policy rather than forcing
`RVSP_ASSUME_RVV`. Omit OpenMP or use a different compiler only when necessary,
and document that change. Sanitizer builds, when supported, need their own build
tree and must not supply performance numbers.

## Performance protocol

Use a quiet machine. Record any external affinity/frequency controls; do not
silently change them between algorithms. Compile scalar/dispatcher objects for
RV64GC and vector objects for RV64GCV as the CMake build does. Preserve exact
commands from `compile_commands.json`; `--flags` is a metadata field, not a
compiler setting. The commands below describe the default CMake Release flags;
update that field if the compiler/build configuration differs.

```sh
python3 bench/run_suite.py --binary current=build/native-rvv/rvsp_bench \
  --output build/native-results/spgemm \
  --algorithms scalar rvv contig adaptive vla-m1 vla-m2 vla-m4 \
    hash hash-mix heap row-auto auto \
  --modes numeric values end-to-end --runs 7 --blocks 3 --batch 20 \
  --compiler gcc \
  --flags='CMake Release: -O3 -DNDEBUG -fopenmp -march=rv64gc -mabi=lp64d -fno-lto; vector objects: -O3 -DNDEBUG -march=rv64gcv -mabi=lp64d -fno-lto'
python3 bench/summarize_suite.py build/native-results/spgemm/raw.csv \
  --output build/native-results/spgemm/summary.csv
python3 bench/tune.py --binary build/native-rvv/rvsp_bench \
  --output build/native-results/tuning --candidate-threads 1 2 4 \
  --compiler gcc \
  --flags='same CMake Release build; retain compile_commands.json'
python3 bench/run_formats.py --binary build/native-rvv/rvsp_formats_bench \
  --output build/native-results/formats --compiler gcc \
  --flags='same CMake Release build; retain compile_commands.json'
```

Replace the example thread grid with counts through the available physical
cores. Keep the tuning grid within its documented bound, or explicitly increase
`--max-configurations`. Report speedup/threads as efficiency and include private
workspace growth. Memory bandwidth saturation requires counters/measurement;
flat scaling alone does not establish it.

`numeric`, `values` and `end-to-end` measure different work and must remain
separate. The tools save raw samples, correctness, input signatures, selected
kernels, workspace and hierarchical bootstrap intervals. Unsupported variants
are skipped, never assigned a timing. New output directories prevent replacement
of previous evidence. See [the full methodology](../bench/PERFORMANCE.md).

For a revision comparison, also build `60177a5` and the current benchmark harness
with `RVSP_BENCH_BASELINE`, using the same native compiler and comparable ISA,
optimization, LTO and OpenMP settings. The original build lacks values-only
execution and new algorithms. Preserve its own build commands and binary hash;
do not compare an emulator baseline to a native current binary. External
competitors and representative Matrix Market suites require separate matched
adapters/datasets and are still pending.

## Evidence to return

Return the exact revision, working-tree status, environment/build/test logs,
capabilities, both build configuration files, benchmark raw CSV, summaries and
metadata JSON, plus any failure output. Identify which tests/kernels were skipped
and why. Keep original files; an image of a speedup chart cannot replace raw
data. Attach these to the PR or provide an agreed artifact location. Do not
enable a candidate AUTO profile merely because it wins these synthetic cases.

## Message to Talha

> Hi Talha, I am preparing a substantial update to RV-Sparse, including additive
> RVV kernel variants, new SpGEMM accumulators, reusable execution plans, OpenMP
> support, and expanded correctness tests and documentation. Existing kernels
> and algorithm IDs are preserved.
>
> Host tests and functional RVV tests under QEMU have passed, but native RVV
> performance validation is still pending. Could you help identify someone who
> can run the correctness and benchmark suites on the target platform?
>
> The supplied SpacemiT X60 configuration now has a ready platform profile.
> Please run `python3 tools/run_platform.py --profile spacemit-x60
> --output build/x60-check-01 --mode check` from the checkout. After that passes,
> run the same command with `--output build/x60-full-01 --mode all`.
> The runner captures compiler/platform/VLEN information, correctness logs,
> raw samples, confidence intervals and per-team workspace growth. Please send
> back `build/x60-full-01.tar.gz` and its `.sha256` sidecar. If a run fails,
> please return that diagnostic bundle too so we can investigate it.
>
> I will share the branch or draft PR once it is available for review. Thanks!

This is a draft for the repository owner to send. No message or branch has been
published as part of the local engineering work.
