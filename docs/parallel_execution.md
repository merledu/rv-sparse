# OpenMP inspector/executor

Build with `make OPENMP=1` or CMake `RVSP_OPENMP=ON`. Explicitly request a team
with `rvsp_spgemm_set_threads(descr, n)` before analysis. Default is one thread;
non-OpenMP builds reject n > 1. Requests are bounded to 1..1024 and useful
workers are capped by the row count.

Analysis partitions contiguous output rows using exact intermediate-product
counts plus one unit per row. Cuts target equal cumulative work, without
multiplying large work counts by the thread count. A single very heavy row is
not split: this is a known scaling limit. Symbolic analysis itself is serial.

Each worker receives a private accumulator/heap/hash region. Regions are rounded
to a 64-byte stride for multiworker execution; returned workspace size and the
configured numeric budget include all workers and padding. Output rows are
disjoint. No allocation, locks or shared accumulator updates occur in numeric
hot loops. Aligning the supplied base to 64 bytes can further reduce false sharing.

If OpenMP provides fewer workers due to dynamic teams, nesting or thread limits,
planned partitions are coalesced so every row is still executed exactly once.
`planned_threads` and `last_threads_used` are queryable. Vector state is checked
on every worker before any vector kernel runs; the library does not enable
thread state or silently change an explicit algorithm. Independent descriptors
and workspaces can execute concurrently. A single mutable descriptor is not
concurrently reentrant.

The test suite compares all available FP32 algorithms to a serial reference
over skewed work and repeated execution. Exercise constrained teams with:

```sh
OMP_THREAD_LIMIT=2 ./bin/test/test_parallel
OMP_DYNAMIC=TRUE ./bin/test/test_parallel
```

Scaling measurements must include thread affinity, physical core topology,
frequency, workspace growth and variability. NUMA placement, parallel symbolic
analysis and splitting a dominant row remain future work. General CI validates
correctness; native hardware measurements determine parallel efficiency.
