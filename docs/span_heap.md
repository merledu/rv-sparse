# Compact-span / heap experiment

SpGEMM ID 16, `scalar_span_heap_f32` (`span-heap` in the harness), is an additive
FP32 alternative. Existing SPA, hash, heap and window variants are unchanged;
DEFAULT and AUTO do not select this experiment.

For each canonical output row, compute its structural span as last-first+1 in
int64. Spans <=4096 use a row-relative FP32 accumulator anchored at the first
column: initialize that span, traverse contributions in A order, then drain the
cached canonical columns. A compact row crossing a global 4096 boundary needs
only one local accumulator. Wider spans delegate to the preserved heap executor
through one-row borrowed views with absolute row offsets. No intermediate values
or cursor schedule are materialized. Stored zeros and cancellation retain their
structural entries. Arithmetic order follows the selected preserved convention.

The inspector uses canonical B-row endpoints to obtain the same structural span
in O(nnz(A)+rows) work, without enumerating extra products. It reserves the maximum
across each planned partition's rows of 4*span bytes for eligible rows, or
16*fan-in bytes for wide rows. Each partition has its own maximum and offset.
This is a maximum, not a sum; exact compact patterns may need much less than
16 KiB. An all-empty product uses the existing one-element fast path. Numeric
execution allocates nothing and supports checked/bound output and private
OpenMP workspaces. Four-byte alignment suffices. Budget includes worker padding.

Compact numeric work is O(P+Z+span); wide work follows O(P log(F+1)+Z) heap
merging. Sparse symbolic analysis still uses the shared multiway union, with its
own cost and retained structure. A nearly empty 4096-wide span may waste clearing
work; a high-fan-in wide row may be slower in heap than global SPA/hash. Neither
the threshold nor native performance is presumed optimal. Manual selection is
required; benchmark setup/reuse and negative cases separately.

`test_span_heap` covers 4096/4097 spans near INT32_MAX, compact rows crossing
global window boundaries, mixed compact/heap rows reusing dirty scratch, exact
workspace size, canaries, bound values and optional threads, against hash. The
registry-enumerating random, numerical stress, allocation and threading suites
also exercise this ID. Platform profiles include it as a candidate; they never
apply a candidate as an AUTO replacement.
