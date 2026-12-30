# SpGEMM algorithms and workspace

Let P be the number of structural intermediate products, Z the output nnz,
N the number of B columns, F the maximum A row length, and U the maximum output
row length. Explicit input zeros contribute to the structure; exact numerical
cancellation retains an output entry. All inputs are canonical CSR.

When P=0, analysis builds an empty output directly with O(rows) retained memory
and one scalar element of numeric scratch, even when B has INT32_MAX columns.
No dense column marker or accumulator sweep is allocated for an empty product.

## Preserved dense SPA family (IDs 0–6)

Gustavson accumulation performs O(P + Z) numeric work using O(N) scratch.
Dense markers determine row unions, followed by insertion/radix sorting.
Scalar and each vector strategy remain independently selectable. The descriptor
retains sorted columns during analysis, reuses count scratch for sorting, and
copies the structure to each ordinary compute output without repeating symbolic work. Numeric
scratch is now exactly 4*max(N,1) bytes; mark/sort buffers belong only to analysis.
Initialization touches at most min(Z,N) entries (with repeated union columns
allowed) instead of always sweeping N. Raw historical entry points retain
their original three-phase workspace contract. Numeric
execution uses caller scratch and performs no allocation. Existing raw kernel
entry points remain available for historical benchmarks.

## Open-addressed hash (ID 7)

Symbolic analysis uses a sorted multiway row union, requiring O(F) temporary
heap storage and O(Z + rows) retained structure. It performs O(P log(F + 1))
work and does not allocate a dense marker indexed by B.cols. The merge order
uses column then A position as a deterministic tie breaker.

Numeric accumulation uses linear probing with multiplicative hashing and a
power-of-two capacity at least twice U. Keys are int32 and values FP32. It
uses 8*capacity bytes, expected O(P + Z) work and a load factor <= 0.5.
Adversarial collisions can increase the worst-case cost to O(P*U). Each key
starts at zero on first touch; draining follows the cached canonical structure.
Only touched slots are cleared between rows. All values are drained before
deleting keys, so deletion cannot break lookup chains. No allocation or sort
occurs during numeric execution. B can have INT32_MAX columns with tiny output.

## Mixed hash experiment (ID 12)

The separate mixed hash variant (ID 12, `scalar_hash_mix_f32`) keeps ID 7 intact
and avalanches high column bits into low bucket bits before linear probing.
The original multiply-and-mask hash maps all columns divisible by a table's
power-of-two capacity to one bucket; regular strides can therefore create long
probe chains even at half load. Two unsigned 32-bit mixing multiplies and xor
shifts trade extra integer work for less low-bit correlation. Memory, expected
and worst-case complexity, arithmetic order and clearing rules match ID 7.
This is scalar FP32, shares the checked hash workspace contract and sorted
symbolic plan, and remains an explicit research override (`hash-mix` in the
benchmark). It is not substituted for an existing kernel or enabled in AUTO.
Compare both regular and adversarial inputs; random-case overhead can regress.

## Numeric heap merge (ID 8)

This kernel seeds one iterator for each nonempty B row referenced by an A row,
builds a min-heap, and merges contributions directly into sorted output values.
The key is (column, A position), preserving the scalar contribution order for
each column. Numeric work is O(P log(F + 1) + Z), workspace is 16*max(F,1)
bytes, with no dense array, probing, clearing sweep or final sort. FP32 is
supported on any scalar C11 host. It trades extra comparisons for very low
scratch use and is especially relevant for small fan-in and very wide output.

## Row-local heap/hash (ID 11)

Rows with A fan-in <= 4 use heap merging; other rows use hash with capacity
based on their exact output nnz. The inspector reserves the maximum chosen
row scratch, rather than summing both strategies or allocating by B.cols.
Numeric execution reuses that storage for each row and never allocates.
The threshold is deterministic and exposed as a separate research algorithm;
DEFAULT and the existing global AUTO policy are preserved. Complexity follows
the selected algorithm per row. This scalar FP32 experiment needs native
workload measurements before any automatic policy change.

The plan owns sorted output columns and per-row product counts; values can
change without repeated symbolic analysis. Changing input indices requires
new work estimation. A descriptor and its workspace are not concurrently
reentrant; independent descriptors and workspaces are safe to use concurrently.

## Bound output and values-only execution

`rvsp_spgemm_bind_output` copies the analyzed structure once into caller storage.
`rvsp_spgemm_compute_values_checked` then updates numerical values, omitting the
O(rows + Z) index copy. It supports every executor and FP32/FP64. Ordinary
compute keeps its unconditional structure refresh for recycled output buffers.

While bound, index buffers and their contents/lifetime must stay unchanged.
Values storage may change. Replaced index pointers, invalidation and new work
estimation require rebinding. Binding identity and normal shape/dtype/scratch
bounds are checked without rescanning indices in the hot path. Rebind after
recycling a buffer even if an allocator returns the same address. Output arrays
must not overlap operands or scratch.

Linux tests make bound row/column pages read-only with mprotect and execute all
available kernels repeatedly. Coverage includes unbound/replaced buffers,
reanalysis, invalidation, changed input values and FP64 reuse. Timing of this
option is recorded separately from ordinary compute.

Tests include hand-computed cases, randomized dense-reference products, empty
shapes/rows, long irregular tails, repeated contributions, cancellation,
dirty workspace reuse and hypersparse dimensions. Native RVV performance is
pending; benchmark results belong in the reproducible performance report.
