# Native platform profiles and benchmark kit

The profiles are configuration files, not downloaded executables or learned
dispatch rules. New platforms get their own JSON file and ID; kernels and
earlier result directories remain unchanged. DEFAULT/AUTO policy is never
modified by this runner.

## SpacemiT X60 / Bianbu

`platforms/spacemit-x60.json` records the user-supplied Linux 6.6.63, GCC 14.2,
Clang 20.1.2, CMake 3.31.6, eight logical CPUs, approximately 15 GiB RAM and
reported cache/frequency data. Those are observations, not native validation
results. V is advertised on all eight harts; `ime` is advertised only on 0-3.
The profile therefore uses ordinary RV64GCV, with no vendor or FP16 extension.
VLEN is deliberately not inferred from the model name. Contradictory lscpu
socket/core fields do not select a physical-core count.

Scalar/core/consumer objects use RV64GC, including scalar-only RISC-V builds
when a vendor compiler defaults to V. Vector objects use RV64GCV with no
cross-ISA LTO. The kit checks native OS/machine, allowed process affinity,
compiler, kernel preservation, build, runtime capabilities and correctness.
It never forces vector state or `RVSP_ASSUME_RVV`. Failure blocks timings and
produces an evidence archive.

Requirements: native Linux, Python 3.9+, CMake 3.18+, GNU Make, a C11 compiler
supporting standard RVV intrinsics for vector profiles, and OpenMP when enabled.
GCC is the X60 default. Clang additionally needs a usable OpenMP toolchain;
missing dependencies are logged, not installed. Sanitizers and objdump are
optional extra checks. No network, sudo, clock/governor changes or package
installation is performed.

## Commands on the board

Run from the current source checkout or extracted source bundle, not from a
cross/emulator build. Use a fresh output name for every invocation:

```sh
python3 tools/run_platform.py --list
python3 tools/platform_info.py --output build/x60-info-01
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-check-01 --mode check
```

The check command builds/tests the release library without a benchmark campaign.
After it passes, a short end-to-end workflow check and then the full experiment:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-smoke-01 --mode all --quick
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-full-01 --mode all
```

`--quick` uses two blocks, two measured batches, two operations/batch and a
reduced grid. It is a workflow smoke check, **not research performance evidence**.
Full mode uses the exact repetitions/cases/algorithms stored in the profile;
it can take substantially longer. A second compiler and optional debug checks:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --compiler clang --output build/x60-clang-check-01 --mode check
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-asan-01 --mode check --sanitizers
```

Sanitizers use a separate Debug build, without OpenMP, and never supply benchmark
timings. If affinity permits fewer than eight logical CPUs, explicitly supply
`--threads 1 2 4` (or a smaller valid grid); the runner refuses oversubscription.
`--jobs 2` changes build concurrency. These options and actual commands are
recorded. Inherited OMP_NUM_THREADS/THREAD_LIMIT are overridden by the chosen
grid. Profile binding is process-local `OMP_PLACES=threads`, `OMP_PROC_BIND=close`
and `OMP_DYNAMIC=FALSE`; it does not rely on the inconsistent physical topology.
There is no permanent machine affinity change.

Inspect configuration on any host without executing it or creating output:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-plan --mode all --plan
```

## Checks and evidence

Correctness precedes all timing. An RVV profile must report compiled **and**
OS-usable V; otherwise it stops after checks. One- and two-thread runtime limits
exercise parallel correctness and partition-local scratch, including nested teams.
After successful correctness and availability checks, the runner records
`rvsp_bench --vector-info`, which reads the standard vlenb CSR for the calling
thread. This mode is also exercised by a CTest smoke check.
It is not an availability probe or a claim that all harts have identical width.
Without usable V the query reports null and executes no V CSR read. The separate
Python inventory itself never executes vector instructions. QEMU tests of this
query returned 128/256/512 as configured and null with V disabled.

When objdump is present, the kit verifies ISA isolation and retains generated
intrinsics/asm/paired-row disassembly. Full mode then runs, sequentially:

* Single-thread FP32 SpGEMM numeric/values/end-to-end across the profile cases
  and all selected preserved/new algorithms, with raw input signatures.
* A bounded numeric thread grid, including a fresh serial baseline. Scaling
  intervals use block bootstrap. Efficiency is blank when last observed teams
  differ from requested/planned counts. Numeric batches observe only their last
  call; this does not prove every call used the same team.
  The `occupancy` case has equal product work and unequal output occupancy;
  summaries include required workspace and growth relative to one thread.
  X60 scaling now includes hash and heap as well as preserved vector candidates.
* Format conversion, payload/padding and checked scalar SpMV.
* Scalar/one-row RVV/paired-row SpMM, matched and mismatched patterns and RHS
  widths. Exact input signatures guard comparisons; unavailable variants skip.

All summaries retain medians and hierarchical bootstrap intervals. Thread and
algorithm order is controlled/randomized as recorded. Frequency and thermal
state are observed before/after where sysfs exports them, not locked. Peak RSS, measured bandwidth,
external competitors and real Matrix Market campaigns are not collected by this
kit. FP64/INT8 have correctness coverage, not new performance campaigns here.

`build/x60-full-01.tar.gz` is the result to return. It contains profile, before/
after machine/source inventories, capability/VLEN data, command logs, exact
compiler configuration, binary hashes, raw CSV, summaries and file checksums.
Build products are left in the local run directory and excluded from the archive.
The runner reopens and verifies the finished archive, then writes an exclusive
`.tar.gz.sha256` sidecar. Packaging/verification failures return nonzero.
Command failures and handled interrupts also package their manifest/logs and
return nonzero; a forced process kill can leave only the partial run directory.
Existing output
directories/archives are never replaced. No automatic upload or publication
occurs. Source-input and binary hashes are checked again at the end; changes
during a run fail it rather than certifying mixed evidence.

Verify a received result archive on Windows or Linux without extraction:

```sh
python3 tools/verify_platform_bundle.py build/x60-full-01.tar.gz
```

This checks every file checksum, exact manifest membership, completed status,
matching before/after source provenance and profile, required evidence and
successful build/correctness command records. It rejects duplicate/unsafe paths,
links, unexpected build products, truncated gzip trailers and oversized inputs.
Use `--allow-failed` to inspect an intact diagnostic failure bundle; its recorded
status remains `failed`. It reports the archive SHA256 for the handoff. Checksums
establish consistency of the package, not independent proof of the measurements
or who produced them. A quick run remains a smoke check after verification.

## Add another platform

Copy `platforms/generic-linux-scalar.json` to a new file, change `id`, description,
system/machine, compiler choices, OpenMP/grid/jobs and observed hardware data.
For native Linux RV64GCV, use the X60 profile as a structural example, replacing
all observations and affinity assumptions. Inspect `--plan`, run `--mode check`,
then `--quick` before a full campaign. Active fields are schema-validated;
typos and unknown algorithms/cases fail. At most 64 algorithm/thread scaling
configurations are accepted. ISA fields apply to RISC-V; the scalar ISA must
exclude V. `reported_hardware` is descriptive and never enables instructions.

Keep existing profile IDs/evidence for reproducibility; add a distinct profile
for materially different experimental policy. A new profile cannot implement
an unsupported OS, draft/vendor ISA or numerical precision by itself. No hardware
speedup or novelty is inferred from merely adding a profile.

## Transport without publishing a branch

The prepared source `.tar.gz` can be copied to a new directory on the board and
extracted there. It includes `SOURCE_REVISION` expanded to the exact Git commit
and all source/tests/profiles, but no `.git` or local build tree. Example:

```sh
mkdir rv-sparse-x60
tar -xzf rv-sparse-platform-kit-COMMIT.tar.gz -C rv-sparse-x60
cd rv-sparse-x60
python3 tools/run_platform.py --profile spacemit-x60 --output build/x60-check-01 --mode check
```

Do not infer archive cleanliness from an enclosing Git repository. Exported
revision and actual normalized source fingerprint are recorded separately.
The inventory and profiles remain usable when Git is absent. The source bundle
is transport for review/testing; no push or merge is required to create it.
