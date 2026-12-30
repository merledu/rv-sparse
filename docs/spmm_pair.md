# Paired-pattern FP32 CSR SpMM experiment

`rvsp_spmm_csr_rowpair_f32` is an independent public entry point. Existing
`rvsp_spmm_csr`, its scalar executor and its one-row RVV executor are preserved.
FP32 canonical CSR input and row-major dense B/C use strides in elements.
SCALAR delegates to the preserved scalar public API. AUTO uses the new vector
executor when available and scalar otherwise; explicit RVV reports unavailable
hardware instead of silently falling back. No existing dispatch default changes.

## Dataflow and contract

Operation-scoped ID `RVSP_SPMM_ALGO_ROWPAIR_F32=1` and registry name
`rvv_spmm_rowpair_f32` are permanent. `rvsp_spmm_kernel_count/info/available`
expose identity, datatype, ISA, executor and runtime availability. The append-only
catalog protects this SpMM identity independently of SpGEMM IDs, as well as the
new raw source hash. Future variants must append their own identity and source.

Adjacent rows with identical ordered column patterns are computed together.
Values may differ, including explicit zeros. For each strip-mined RHS tile,
two LMUL=1 vectors accumulate separate output rows. Each sparse column loads
one unit-stride RHS vector and supplies both accumulators. The per-output
contribution order stays in canonical column order; no horizontal reduction or
cross-row reassociation occurs. Rows that do not match, including an odd tail,
use the preserved one-row LMUL=2 RVV helper through a borrowed CSR row view.
Empty rows write zeros without touching B. Output padding is untouched.

Pattern detection is O(nnz(A)) per call and compares actual columns after row
lengths, avoiding hash-collision assumptions. Arithmetic work remains
2*nnz(A)*nrhs structural FLOPs and O(nnz(A)*nrhs) time, with O(1) scalar and
vector-register scratch and no allocation in the vector executor. Matched
pairs can halve RHS value bytes relative to executing two rows separately,
assuming their tiles and cache behavior are comparable. The smaller LMUL can
increase strip-mining and store instruction counts. The unchanged fallback
plus pattern checks may regress when patterns differ. This is not a native
speedup claim or a universal recommendation.

The public wrapper validates canonical CSR, FP32, supported backend, strides,
representable dense extents, required pointers and exact B==C aliasing before
unchecked execution. Arrays must have sufficient capacity and must not overlap
operands or each other. Raw pointers cannot reveal arbitrary overlap/capacity.
Nonempty vector extents are bounded by PTRDIFF_MAX bytes. Scalar delegation
performs the original API's checks as well. A zero-width RHS is a no-op after
validating the requested backend. FP64 and reduced-precision variants are not
implemented by this entry point. It requires ordinary RV64GCV, without vendor
matrix or non-temporal extensions.

## Validation and performance protocol

`test_spmm_pair` compares matched and unrelated patterns to scalar CSR SpMM at
RHS widths 1/3/7/17/63/127/137. It covers partial pattern mismatch, empty pairs,
odd trailing rows, distinct row values, explicit zero times NaN, nontrivial
strides, padding canaries, zero dimensions, invalid canonicality, NULLs,
overflow, unavailable vectors and precision/backend rejection. Run the vector
suite under QEMU at VLEN 128/256/512; emulator timings do not establish speed.

Build the optional `rowpair_bench` executable and compare `--variant scalar`,
`--variant rvv` and `--variant rowpair` on native hardware. Use both
`--pattern paired` and `--pattern mixed`, identical shape/flags and a fresh
artifact directory. `--nrhs`, `--rows`, `--runs` and `--batch` control the case.
`--header` emits CSV field names. Defaults are 513x2048 CSR with 16 entries/row,
137 RHS columns, three warmup batches, seven measured batches and 20 executions
per batch. Every batch uses compiler barriers exposing the full output and
validates outside timing. Public-wrapper validation/pattern detection are timed;
allocation and generation are excluded. Unavailable variants exit 77. The
standalone CSV is per process; use randomized process blocks and record CPU,
compiler, exact flags, revision, affinity and vector configuration separately.
Native RVV performance remains pending.

## Design provenance

The supplied [SKL repository](https://github.com/crissmath/skl) was inspected at
revision `a556fccc3dd07d75fe76391089d1f84190435574`. Its portable dense FP32 GEMM
and GEMM documentation motivate reusing RHS vectors across independent row
accumulators and keeping ISA-specific variants explicit. Its README identifies
it as the SiFive Kernel Library; that revision has an MIT license with SiFive
copyright notices. No SKL source, assembly, headers or data were copied into
this implementation. This sparse paired-pattern design is newly written under
the project's GPL-3.0-only license. It is not a claim of research novelty.
Vendor-tuned SKL scheduling and Xsfmm instructions are not part of this generic
RVV experiment.
