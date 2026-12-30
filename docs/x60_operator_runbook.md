# X60 operator runbook

Run correctness before collecting native timings. The built-in `spacemit-x60`
profile uses standard RV64GCV and logical thread counts 1/2/4/8. It records VLEN
instead of inferring it from the model. The complete procedure and evidence
format are described in [the platform guide](platform_benchmarks.md).

## Connection and source identity

Configure a working SSH alias named `rvsp-x60` outside this repository. Keep
credentials, addresses and private keys outside Git. Verify the machine first:

```powershell
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes rvsp-x60 'uname -srm; hostname; lscpu; python3 --version; gcc --version; cmake --version'
```

Expected hardware is the supplied SpacemiT X60, eight logical CPUs and approximately
15 GiB RAM. Check that the architecture is `riscv64` before running the profile.
An SSH authentication failure must be resolved before transfer or execution;
the runner itself does not install software or configure authentication.

From the repository root in PowerShell, export the exact clean revision:

```powershell
if (git status --porcelain) { throw 'Commit or preserve local changes before exporting.' }
$rvspRevision = git rev-parse --short=12 HEAD
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve the source revision.' }
$rvspArchive = "build/rv-sparse-x60-$rvspRevision.tar.gz"
if ((Test-Path -LiteralPath $rvspArchive) -or (Test-Path -LiteralPath "$rvspArchive.sha256")) {
    throw 'Choose a fresh archive name; existing evidence must be preserved.'
}
git archive --format=tar.gz --prefix=rv-sparse/ "--output=$rvspArchive" HEAD
if ($LASTEXITCODE -ne 0) { throw 'Source export failed.' }
$rvspDigest = (Get-FileHash -LiteralPath $rvspArchive -Algorithm SHA256).Hash.ToLowerInvariant()
$rvspLeaf = Split-Path -Leaf $rvspArchive
$rvspChecksumLine = $rvspDigest + '  ' + $rvspLeaf + [char]10
[IO.File]::WriteAllText([IO.Path]::GetFullPath("$rvspArchive.sha256"), $rvspChecksumLine, [Text.Encoding]::ASCII)
ssh rvsp-x60 'mkdir -p rv-sparse-runs'
if ($LASTEXITCODE -ne 0) { throw 'Cannot create the remote run directory.' }
scp $rvspArchive "$rvspArchive.sha256" rvsp-x60:rv-sparse-runs/
if ($LASTEXITCODE -ne 0) { throw 'Transfer failed.' }
Write-Output "Transferred revision $rvspRevision"
```

`SOURCE_REVISION` expands to the exported commit. Record the printed revision,
then connect with `ssh rvsp-x60`. In the following Linux commands, replace the
revision value with that printed value:

```sh
cd ~/rv-sparse-runs
RVSP_REV=replace_with_export_revision
RVSP_ARCHIVE="rv-sparse-x60-$RVSP_REV.tar.gz"
sha256sum -c "$RVSP_ARCHIVE.sha256" &&
mkdir "run-$RVSP_REV" &&
tar -xzf "$RVSP_ARCHIVE" -C "run-$RVSP_REV" &&
cd "run-$RVSP_REV/rv-sparse"
cat SOURCE_REVISION
```

An existing run directory intentionally stops extraction. Use a separate fresh
run directory for a repeat. Check the extraction succeeded before proceeding.

## Execute on the board

Run each stage only after the preceding stage passes:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --compiler gcc --output build/x60-gcc-check-01 --mode check
python3 tools/run_platform.py --profile spacemit-x60 --compiler gcc --output build/x60-gcc-smoke-01 --mode all --quick
python3 tools/run_platform.py --profile spacemit-x60 --compiler gcc --output build/x60-gcc-full-01 --mode all
python3 tools/verify_platform_bundle.py build/x60-gcc-full-01.tar.gz
```

`check` builds the library and runs correctness and runtime-limit tests. `quick`
checks the complete workflow with reduced repetitions. Full mode collects the
profile's numeric, values-only and end-to-end measurements, scaling, formats and
SpMM results. Use the full run for reports. Keep the machine otherwise idle and
the revision unchanged. Use a persistent terminal if the SSH session may drop.
The final numeric team observation does not establish that every call used the
same team; retain the recorded observation limits when interpreting scaling.

Optional additional checks, separate from performance collection:

```sh
python3 tools/run_platform.py --profile spacemit-x60 --compiler gcc --output build/x60-gcc-asan-01 --mode check --sanitizers
python3 tools/run_platform.py --profile spacemit-x60 --compiler clang --output build/x60-clang-check-01 --mode check
```

These require the corresponding installed sanitizer/OpenMP runtimes. Capture a
missing-runtime failure; do not substitute its timings for the Release campaign.
If CPU affinity permits fewer than eight CPUs, explicitly pass a smaller grid,
such as `--threads 1 2 4`, and record that choice. Never reuse an output name.

## Retrieve and review evidence

From PowerShell, retrieve into a fresh local directory:

```powershell
$rvspLocalEvidence = "build/x60-evidence-$rvspRevision"
New-Item -ItemType Directory -Path $rvspLocalEvidence -ErrorAction Stop
$rvspRemoteEvidence = "rvsp-x60:rv-sparse-runs/run-$rvspRevision/rv-sparse/build/x60-gcc-full-01.tar.gz"
scp $rvspRemoteEvidence "$rvspRemoteEvidence.sha256" $rvspLocalEvidence
if ($LASTEXITCODE -ne 0) { throw 'Evidence transfer failed.' }
python tools/verify_platform_bundle.py "$rvspLocalEvidence/x60-gcc-full-01.tar.gz"
```

Return a failure archive and its checksum if a stage fails; if no archive was
created, retain terminal output. Verification checks package consistency and
recorded command outcomes. It does not independently prove the measurements.
Before marking a PR ready, review failures/skips, actual teams, build flags,
source/binary identities, raw samples and regressions. Native X60 evidence and
maintainer approval remain required before merging.
