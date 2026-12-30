# Engineering audit and baseline

Audit date: 2026-11-27. Starting revision: `60177a5`.

## Existing architecture

The public C API exposes borrowed/owned CSR descriptors, one-shot SpGEMM and
an FP32 inspector/executor descriptor. The current family shares a Gustavson
driver, byte markers, touched columns and insertion/radix sorting. Scalar,
RVV indexed, contiguous and adaptive accumulation are independent sources.
The legacy directory also contains FP64 and INT8 prototypes and wrappers;
these are not equivalent to the new FP32 descriptor implementation (in
particular, some legacy kernels prune numerical zeros).

Symbolic counting walks every intermediate product, allocates O(B.cols)
markers/touched storage, then prefix sums row counts. First numeric execution
walks the structure again to fill/sort columns. The descriptor caches only
the address of the most recently filled output. Numeric execution clears a
dense O(B.cols) FP32 accumulator on every call and drains touched columns
after each row. Analysis is reusable when only values change.

## Findings and causes

| Finding | Cause / implication |
| --- | --- |
| Descriptor analysis accepts unchecked CSR | Malformed row pointers/indices can reach unchecked hot loops. Canonical validation must precede analysis. |
| One-shot FP32 validation ignores declared nnz | A raw pointer checker cannot establish array capacity; validate descriptor bounds before inspecting indices. |
| Empty shapes/NULL empty value arrays rejected | Lifecycle and descriptor assumptions exclude legitimate zero products. |
| Dense workspace scales with column dimension | Hypersparse, wide matrices pay initialization and allocation costs unrelated to actual output. |
| Repeated symbolic walks and sorting | Count, fill and numeric enumerate the same B rows; cache a complete symbolic structure in the plan. |
| RVV offsets wrap for columns >= 2^30 | ei32 byte offsets formed by shifting a 32-bit column by two lose high bits. Require an explicit bound or a safe wider-offset variant. |
| Vector configuration inside every span | Short rows amortize neither vsetvl nor indexed memory latency. LMUL=2/4 is fixed without target evidence. |
| Adaptive/contiguous rescan B column runs | Repeated A references repeat structural inspection and may switch e32m2/e32m4 frequently. |
| Gather/scatter and dependent accumulator updates | Indexed traffic, cache/TLB misses and read-modify-write dependencies can dominate FLOPs; a bandwidth-only model is incomplete. |
| No runtime vector-state dispatch | Compile-time V does not establish OS permission; compiling all code for V cannot guarantee scalar fallback. |
| OPENMP changes flags only | Current modern numeric kernels are serial; irregular work requires private scratch and work-aware partitions. |
| Make omits header dependencies | Editing shared .inc/.h files may leave stale objects. Configuration changes can reuse incompatible objects. |
| Only two active test executables | Fixtures cover basic FP32 paths but not randomized dense-reference cases, workspace limits, index boundaries or format conversions. |

Register pressure, cache blocking, prefetching, instruction scheduling and
native scaling require target measurements. They are research hypotheses,
not measured bottlenecks on this host.

## Baseline validation

Host: Windows x86-64, MSYS2 UCRT GCC 16.2.0, `-O3 -flto -march=native`.
`make -j4 test`: PASS, 27 descriptor checks and 24 reference checks.
Three unavailable RVV strategies are explicitly skipped. Existing generator
sources emit ignored OpenMP pragma warnings when OpenMP is disabled; GCC LTO
also emits a conservative symbolic scratch-size warning in one example.

No native RISC-V hardware is connected. RVV timings and cross-architecture
speedups must not be inferred from host timings or emulator execution.

## Implementation priorities

1. Validate boundaries, preserve all existing algorithm identities, add tests.
2. Add separately named portable RVV variants; inspect cross-generated assembly.
3. Add bounded hash and heap kernels, reusable symbolic plans and explainable
   selection with explicit overrides.
4. Add useful conversion and SpMV/SpMM foundations with round-trip validation.
5. Add private-workspace parallel execution, reproducible benchmark/tuning
   tools and CI, then report measured results and remaining work.

## Architectural references

* [Ratified RISC-V V 1.0 specification](https://docs.riscv.org/reference/isa/v20260120/unpriv/v-st-ext.html):
  VLEN/ELEN, SEW/LMUL, VL/VLMAX, indexed byte offsets and vector state.
* [RVV intrinsic specification](https://github.com/riscv-non-isa/riscv-rvv-intrinsic-doc/tree/v1.0.x).
* [Linux vector userspace support](https://docs.kernel.org/arch/riscv/vector.html):
  auxiliary-vector capabilities and per-thread vector policy.
