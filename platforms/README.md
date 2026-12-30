# Platform configurations

`spacemit-x60.json` targets the user-reported Bianbu/Linux RV64 X60 machine.
`generic-linux-scalar.json` is a template and local workflow-test configuration.
Hardware observations do not enable instructions or declare successful results.
The [runner guide](../docs/platform_benchmarks.md) gives commands and artifact
semantics; [inventory](../docs/platform_info.md) captures the actual machine.

To add a platform, copy a profile to a distinct JSON filename/ID and edit:

| Fields | Purpose |
| --- | --- |
| schema, id, description | Version 1 and stable configuration identity |
| system, machine | Native platform guard; `any` is allowed for scalar machine only |
| compilers | Allowed compiler command names; first is default |
| rvv, openmp | Requested build features, validated by build/runtime checks |
| scalar_isa, vector_isa | RISC-V compile ISA; scalar baseline excludes V |
| threads, build_jobs | Explicit grid starting at 1, bounded by actual affinity; build concurrency |
| environment | Process-only OMP_DYNAMIC/PROC_BIND/PLACES |
| benchmark | Cases, algorithms, phases, repetitions, scaling grid and RHS widths |
| reported_hardware | Descriptive observations/source, never a substitute for inventory |

Example:

```sh
cp platforms/generic-linux-scalar.json platforms/my-platform.json
# Edit its id, constraints and observations before running.
python3 tools/run_platform.py --profile my-platform --output build/my-plan --plan
python3 tools/run_platform.py --profile my-platform --output build/my-check-01 --mode check
```

Keep previous profiles/evidence available. Do not overwrite another platform or
kernel to introduce one. New OS/ISA/precision support can require code and tests;
a configuration file alone cannot supply it. Native RVV results remain pending
until the corresponding machine runs the suite and returns its evidence.
