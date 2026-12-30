# Cursor-window SpGEMM experiment

IDs 13 (`scalar_window_f32`) and 14 (`rvv_window_f32`) are independent additions.
ID 15 (`rvv_window_asm_f32`) adds a separate GNU extended-asm implementation.
All previous IDs, executors and defaults remain unchanged. Select them explicitly;
AUTO is not calibrated for this experiment. FP32 canonical CSR is required.

## Dataflow and bounds

The cached canonical output columns identify occupied 4096-column windows.
For each output row, initialize one monotone cursor per A entry into its B row.
Within each occupied window, clear only the local output slots, consume each
cursor's B span up to the window end, accumulate at `global_col-window_base`,
then drain the sorted output slots. Skip unoccupied windows without visiting
the intervening coordinate range. No list of intermediate numerical products,
global histogram or O(B.cols) numeric buffer is materialized.

If F is maximum A-row fan-in in a planned partition, scratch is
`4*min(max(B.cols,1),4096) + 4*F` bytes for that nonempty partition. The
descriptor's existing P=0 fast path needs just one scalar element. Workspace
budgets sum the partition-local regions and alignment. Empty partitions reserve
no region; reduced runtime teams still use each partition's own scratch.
All cursors use int32 storage;
four-byte FP32 scratch alignment is sufficient. Window upper bounds use int64
arithmetic so the final window remains safe near INT32_MAX columns.

For row i with P_i products, Z_i outputs, fan-in F_i and T_i occupied windows,
numeric work is O(P_i + Z_i + F_i*T_i). Each B element is consumed once, but every
occupied window scans all A entries. Fragmented output can therefore regress
against hash or global SPA. Symbolic analysis uses the existing deterministic
sparse multiway union (no dense dimension-sized marker), with its separately
documented O(P log(F+1)) cost and retained canonical indices. This trades index
traffic and window scheduling against a bounded accumulator footprint.

Per-column A contribution order is preserved. Structural zeros/cancellation
are retained; stored zero contributions are still evaluated. Repeated execution,
bound values-only output and OpenMP private scratch share the normal contracts.
No allocation occurs inside numeric execution.

## RVV decisions

The vector variant keeps e32,m1 data and local offsets. Spans shorter than eight
entries use scalar updates. Fully contiguous spans use unit-stride loads/FMA/
stores; others use gather/FMA/scatter. Canonical B guarantees unique indices
within a span, preventing conflicting vector scatter lanes. Duplicate outputs
across A entries are processed in sequence. Every loop advances by returned VL.
Rebasing before the byte shift keeps ei32 offsets below 16 KiB even when global
column numbers approach INT32_MAX. FMA can differ from scalar last bits.

The generic RV64GC dispatcher remains separate from the RV64GCV object and checks
thread vector permission. No vendor extension, fixed VLEN or native speedup is
assumed. Fixed window width and short-span threshold are explicit experiments;
changing either for a new performance variant requires a separate source/ID.

## Explicit assembly variant

ID 15 (`window-asm` in the benchmark) preserves the same cursor/window driver,
scratch and arithmetic order. Its RV64GCV helper explicitly issues vsetvli,
unit-stride or ei32 gather loads, vfmacc.vf and matching stores using separate
v8/v9/v10 m1 registers. It advances by actual VL and declares early-clobber VL,
floating/integer operands, vector-register clobbers and memory side effects.
There are no vendor instructions or assumed fixed VLEN.

The helper is deliberately noinline: the ABI call makes VL/vtype caller-saved
state explicit to the compiler. Its asm path contains no compiler intrinsics;
inlining an unmodelled vtype change into an intrinsic driver could invalidate
compiler vsetvli elimination assumptions. A memory clobber alone would not model
that vector state. Small spans retain a scalar path. The call and conservative
clobbers may cost more than compiler-selected intrinsics. This is an auditable
comparison experiment, not evidence that hand assembly is faster. Keep ID 14
available and compare native timings and assembly on each compiler/platform.

## Research context and evaluation

The user supplied [MAGNUS](https://arxiv.org/pdf/2501.07056), whose locality
generation motivates studying bounded accumulators. This implementation was
written independently. It uses monotone cursors and a retained output pattern;
it is not a reproduction of the paper's hierarchical expansion, AVX-512 sorting
or tuning model. No source, pseudocode or reported performance was copied.

Test `test_window_spgemm` covers boundary columns, INT32_MAX dimensions, dense
and gathered spans, tails, empty rows/products, dirty scratch, budgets/canaries,
cancelled/explicit zeros, bound reuse and optional threads, against hash results.
Generic random, numerical stress, allocation and threading suites also enumerate
these IDs. Run VLEN 128/256/512 and no-vector tests before claiming portability.

Compare wide fragmented, high-overlap clustered, banded and hypersparse cases.
Report analysis/numeric/values/end-to-end separately, workspace, active-window
overhead, confidence intervals and regressions. Native counters are needed to
test whether reduced cache misses outweigh extra cursor visits. Neither a novel
algorithm claim nor a publishable performance claim follows from implementation
alone; both require prior-art review and representative native evidence.
