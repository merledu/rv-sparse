# Registry, inspection and dispatch

`rvsp_spgemm_kernel_count/info` enumerate an immutable table, including unavailable
kernels. Numeric IDs and names are permanent. Each entry states operation,
format, datatype, ISA, accumulator and threading support. Availability is a
separate runtime query. Register a new source/symbol and append a new entry;
do not overwrite a row. Registry tests pin baseline identities and uniqueness.

DEFAULT (ID 0) remains scalar SPA. AUTO (ID 9) is an explicit opt-in through
`rvsp_spgemm_set_algo` or `RVSP_BACKEND_AUTO`. The first deterministic policy is:

1. B.cols > 65536 and maximum A fan-in <= 4: heap.
2. Dense scratch exceeds the requested numeric budget, or B.cols > 4096 and
   mean intermediate products per row < B.cols/16: hash.
3. RVV is usable, maximum B row >= 16 and at least 60% of B entries are in fully
   contiguous rows: the new VLA m1 hybrid.
4. Otherwise scalar SPA.

If hash does not fit the numeric budget, AUTO tries heap, then reports
`RVSP_ERROR_INSUFFICIENT_WORKSPACE` if that also fails. Explicit algorithms
never silently change. `rvsp_spgemm_get_selected_kernel` returns the concrete
implementation and a reason. These are initial research heuristics, not a
trained cost model or a guarantee of faster execution. Tune them only with
representative native measurements. Manual selection preserves every baseline.

Analysis validates canonical input, measures exact product counts, maximum row
lengths, mean/variance of row work, full contiguous-row fraction, exact output
density, products/output ratio, numeric scratch and retained structure bytes.
`rvsp_spgemm_get_stats` exposes these diagnostics after work estimation.

## Performance model

P = sum over A entries of the length of the referenced B row. The arithmetic
convention is exactly **2P FLOPs**, including the first multiply/add into zero
and operations involving stored numerical zeros. This is a structural work
estimate, not an instruction count.

The scalar SPA logical traffic approximation is `16P + 16*nnz(A) + 8Z + 4*(M+1)`:
B index/value and accumulator read/write per product, A index/value and two B
row pointers per A entry, C index/value, and output row pointers. It excludes
cache reuse, write allocation, repeated structure copies, clearing, sorting,
hash probes and heap metadata. Arithmetic intensity is `2P / logical_bytes`.
It is not measured DRAM traffic, a bound on actual bandwidth, or a valid hash
kernel traffic model. Cache latency, indirect dependencies and vector indexed
memory throughput require hardware counters and kernel-specific analysis.

`rvsp_spgemm_compute_checked` validates actual numeric scratch size/alignment.
Use it in new code. The original unsized compute function remains ABI compatible
and necessarily relies on the caller's allocation-size contract. Workspaces
must not overlap operands, output or other simultaneous executions. Numeric
budgets do not limit symbolic or retained-structure allocations.
