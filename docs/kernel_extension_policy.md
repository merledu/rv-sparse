# Kernel preservation and extension policy

Existing kernels are permanent experimental baselines. A contribution that
introduces a new algorithm, ISA strategy, LMUL, dataflow or tuning experiment
must add a new source, symbol, algorithm ID and registry name. It must not
replace another implementation or silently repoint an existing ID.

* Keep algorithm numeric IDs stable and append new IDs; never recycle them.
* Keep scalar, indexed RVV, contiguous, adaptive and legacy sources available.
* Correctness fixes to an existing implementation are allowed and require a
  regression test and a focused commit. Performance alternatives get new IDs.
* Keep manual algorithm selection available even when AUTO chooses differently.
* An unavailable ISA must be reported as unavailable, not counted as tested.
* Register each new implementation with requirements, workspace strategy and
  documentation. Compare it with the preserved baseline before changing AUTO.
* Do not delete an old kernel merely because a new one wins on one matrix.

See `CONTRIBUTING.md` for the source/test/benchmark workflow. The kernel
registry and preservation checks enforce stable identities and continued
availability of the baseline implementations.

`python3 tools/check_kernels.py` checks `kernels/catalog.json`: all published
IDs, names, datatype/ISA requirements and executor symbols are fixed; protected
kernel `.c/.inc` files are hashed with normalized line endings. Adding a kernel
requires tests and `--extend`, which appends entries and refuses to alter old
ones. CI runs this check. It detects accidental replacement/removal; it is a
review guard, not protection against a contributor deliberately editing the
guard itself.

For a regression-tested correctness repair, `--extend
--accept-correctness-fixes 'reason and regression test'` records the changed
sources and justification. It still refuses to remove a source or repoint an
ID. Use a focused fix commit; performance alternatives always get new sources.
`AGENTS.md` applies this workflow to future coding agents as well.
