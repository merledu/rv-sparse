# Research roadmap and remaining acceptance work

The implemented foundation keeps reproducible baselines and complete tested
executors. It does not yet establish native RVV competitiveness.

1. **Native RV64GCV evaluation.** Run the preserved and new LMUL variants on
   multiple VLEN/cache implementations. Record compiler, affinity, frequency,
   latency confidence intervals, workspace, spills, dynamic vsetvl counts and
   indexed-memory throughput. Use hardware counters; emulator timings are invalid.
2. **Real matrices and competitors.** Add same-hardware SuiteSparse/GraphBLAS,
   Eigen and other applicable adapters with matching precision, zero semantics
   and timing boundaries. Extend the original Matrix Market suite; include
   medium/large application matrices and explicit conversion amortization.
3. **Dispatch calibration.** Use held-out workloads to revise explicit AUTO.
   Hash collisions, highly overlapping products and cache footprint can defeat
   initial heuristics. Profiles remain recommendations until independently
   validated. Keep every manual algorithm/ID and scalar DEFAULT available.
4. **Workspace and symbolic scaling.** Per-partition sparse capacities now
   avoid replicating the global maximum, including with reduced OpenMP teams.
   Parallelize symbolic unions/prefix
   sums, study timestamp SPA and reusable product-to-output schedules, and
   measure memory peaks as well as logical payload. Current symbolic analysis
   is serial and cached once per pattern.
5. **Vector format kernels.** Register-blocked BSR and masked across-row SELL
   are promising experiments. Current format-specific SpMV baselines are scalar;
   padding/index savings alone do not prove speedup. Optimize with measurements.
6. **Parallel heavy rows.** Work-based row cuts cannot split one dominant row.
   Study partial row reduction, task scheduling, NUMA placement and bandwidth
   saturation before claiming scaling beyond the measured host.
7. **Precision and operations.** Add modern FP64 RVV SpGEMM only after validation.
   INT32 inputs, BF16/FP16, SpADD, SDDMM and triangular solves remain future work.
   Reduced precision requires explicit ISA/toolchain feature detection and a
   rounding/overflow contract. No placeholder compute API pretends support.
8. **Allocator/ABI evolution.** Consider user allocators and external kernel
   registration with a versioned ABI after practical use of the immutable
   built-in registry. Preserve public struct layouts and all existing IDs.

All new experiments must follow `kernel_extension_policy.md`: additive source,
symbol and ID, correctness tests, measured evidence and a separate commit.
