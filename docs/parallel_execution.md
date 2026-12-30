# OpenMP inspector/executor

Build with `make OPENMP=1` or CMake `RVSP_OPENMP=ON`. Explicitly request a team
with `rvsp_spgemm_set_threads(descr, n)` before analysis. Default is one thread;
non-OpenMP builds reject n > 1. Requests are bounded to 1..1024 and useful
workers are capped by the row count.

Analysis partitions contiguous output rows using exact intermediate-product
counts plus one unit per row. Cuts target equal cumulative work, without
multiplying large work counts by the thread count. A single very heavy row is
not split: this is a known scaling limit. Symbolic analysis itself is serial.

Each planned partition receives a private accumulator/heap/hash region sized
only for its rows. Hash capacity follows the largest output row in that partition;
heap/window/span sizing uses the same preserved workspace contracts on borrowed
row views. A partition with no output reserves no region. Regions are rounded
to 64-byte multiples for multiworker execution; returned workspace size and the
configured numeric budget include all regions and padding. Output rows are
disjoint. No allocation, locks or shared accumulator updates occur in numeric
hot loops. Aligning the supplied base to 64 bytes can further reduce false sharing.

If OpenMP provides fewer workers due to dynamic teams, nesting or thread limits,
each actual worker executes its assigned planned partitions sequentially, using
each partition's own offset and capacity. Adjacent partitions are never passed
to a kernel with a smaller unrelated region. Every row still executes once.
`planned_threads` and `last_threads_used` are queryable. Vector state is checked
on every worker before any vector kernel runs; the library does not enable
thread state or silently change an explicit algorithm. Independent descriptors
and workspaces can execute concurrently. A single mutable descriptor is not
concurrently reentrant.

The plan retains two size_t fields per partition for offset/capacity (16 bytes
on the tested 64-bit targets) and one additional allocation. With reduced
runtime teams, initialization occurs separately for assigned partitions.
Uniform capacities can have no scratch saving; latency and peak process memory
must be measured independently from the required scratch counts.

The test suite compares all available FP32 algorithms to a serial reference
over skewed work and repeated execution. `test_partition_workspace` additionally
checks FP32/FP64, exact budgets, dirty scratch/canaries, bound output, empty
partitions and nested teams. For its equal-product fixture, four-worker FP32
hash scratch is 11,264 bytes rather than the former 32,768; FP64 is 16,896 rather
than 49,152. These are exact storage counts, not latency or peak-RSS claims.
An all-empty product needs one scalar element regardless of the planned team.
Exercise constrained teams with:

```sh
OMP_THREAD_LIMIT=2 ./bin/test/test_parallel
OMP_DYNAMIC=TRUE ./bin/test/test_parallel
OMP_THREAD_LIMIT=1 ./bin/test/test_partition_workspace
OMP_THREAD_LIMIT=2 ./bin/test/test_partition_workspace
```

Scaling measurements must include thread affinity, physical core topology,
frequency, workspace growth and variability. NUMA placement, parallel symbolic
analysis and splitting a dominant row remain future work. General CI validates
correctness; native hardware measurements determine parallel efficiency.
