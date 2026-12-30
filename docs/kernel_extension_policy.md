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
registry and preservation checks added during this development enforce stable
identities and continued availability of the baseline implementations.
