# Experiments to develop into research

These are hypotheses and proposed evaluations, not finished papers, novelty
claims or substituted experimental evidence. The supplied MAGNUS paper and SKL
repository informed the questions; the new implementations were written
independently. Provenance and concrete differences are recorded in
[window SpGEMM](window_spgemm.md) and [paired-pattern SpMM](spmm_pair.md).
Rewriting code alone does not establish algorithmic novelty. Review segmented
accumulators, inspector/executor work and register-blocked sparse kernels before
claiming an original contribution.

## Persistent structure versus expanded products

Hypothesis: for repeated numeric SpGEMM with a fixed pattern, canonical output
windows and monotone B cursors can bound numeric scratch without storing all
intermediate products. The current implementation is one testable baseline.
Its O(P+Z+sum(F_i*T_i)) numeric bound exposes the likely failure mode: many
occupied windows and high fan-in multiply scheduling/index traffic.

Compare global SPA, both hash families, heap and cursor-window with matched
arithmetic, including symbolic cost and retention. Sweep column dimension,
fan-in, occupied windows, overlap, clustered versus scattered support, reuse
count and available scratch. Measure native latency intervals, instructions,
cache misses, index/value traffic and peak memory. Separate the existing
symbolic multiway-merge cost from numeric locality. A convincing contribution
would need a general selection model or improved scheduling and held-out
real-world evidence, not only a favorable synthetic case.

## Shared sparse patterns for register reuse

Hypothesis: equal-pattern row groups in sparse-dense multiplication can amortize
RHS loads across independent accumulators on ordinary RVV. Adjacent pairs are
the delivered baseline; larger groups and a reusable pattern inspector are
future variants. Account for pattern-discovery cost, grouping/reordering,
register pressure, LMUL, RHS width, row length and the fraction of usable pairs.

Compare unchanged one-row SpMM, the new paired executor and relevant native
libraries on structured/block/application matrices plus mismatched controls.
Report vector loads, spills, total time and setup amortization across reuse.
Keep scalar and ISA-qualified paths distinct. Investigate whether reduced
loads matter once RHS data are already cached; logical byte savings do not
guarantee lower latency or DRAM traffic.

## Intrinsics versus explicit assembly

Hypothesis: a small explicit schedule may reduce compiler-dependent instruction
changes, but ABI calls/clobbers can erase that advantage. IDs 14 and 15 expose
this comparison without replacing either implementation. Sweep compiler,
optimization settings, VLEN, contiguous/gather spans, short contributions and
thread count. Preserve object disassembly and raw timings at every revision.

Audit VL/vtype state, register clobbers, aliasing, FMA behavior and scalar
fallback before considering speed. Static opcode presence/counts and QEMU
timings cannot establish a native win. If the compiler emits equivalent or
better code, keep that negative result and prefer intrinsics for routine use.

## Minimum evidence for a paper draft

Start from a precise question, prior-art distinction and falsifiable hypothesis.
Keep matching precision/zero semantics, complete environment metadata, exact
revisions, independent references, raw samples, uncertainty and negative results.
Use representative held-out matrices and same-hardware competitor adapters.
Record setup/conversion/reuse separately; include peak memory and actual thread
observations. Native RVV hardware and an independent reproduction are still
required. Do not manufacture plots, results, citations or novelty statements
to fill missing experiments.
