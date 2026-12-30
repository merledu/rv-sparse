# SpMV and SpMM foundations

Include `rv_sparse_ops.h`. CSR operations support FP32/FP64 and infer the element
type from A. SpMV computes y=A*x. SpMM computes C=A*B with row-major dense B/C,
explicit element strides and any nonnegative number of right-hand sides.
Leading dimensions must cover nrhs; dense address arithmetic is checked for
size_t overflow. Output padding is untouched, and empty rows are written zero.
Inputs and output must not overlap. There is no alpha/beta interface yet.

The scalar SpMV kernel performs O(nnz) work with O(1) extra storage. Scalar SpMM
blocks the dense RHS into `RVSP_SPMM_TILE` columns (default 64), reuses the sparse
row for each tile, and traverses B/output columns contiguously. It performs
O(nnz*nrhs + rows*nrhs) work, with O(1) scratch. FP32 and FP64 instantiate one
shared scalar implementation. Autovectorization is allowed but not guaranteed.

FP32 BSR and SELL/ELL SpMV are complete scalar format-specific baselines. BSR
skips structural bitmap padding and clips partial block columns. SELL follows
real row lengths and scatters results to original row IDs, so padding never
becomes a stored zero multiplication. Their cost includes padded block/slice
storage traversal where relevant. They provide reference points for future
register-blocked BSR and across-row SELL RVV kernels.

Public operation wrappers validate canonical input before execution. This cost
is included when timing those wrappers; do not compare that timing to a raw
unchecked competitor kernel. Internal math loops are separate and allocate no
memory. SELL validation uses O(rows) temporary storage for permutation checking.

Tests compare against direct CSR/dense reference calculations, cover empty
rows, stored zeros, rectangular edges, several slice/block sizes, dense-stride
padding, RHS tails, unsupported backends and extent overflow. Native RVV timing
and same-hardware competitor evaluation are reported separately when available.

## RVV CSR executors

Separate FP32 and FP64 RV64GCV sources instantiate a shared VLA implementation.
Explicit `RVSP_BACKEND_RVV_INTRINSICS` requires runtime vector-state availability;
AUTO chooses RVV when available and otherwise scalar. Scalar selection stays
available for comparisons. The mixed-ISA build keeps dispatch outside vector
translation units.

SpMV loads values and indices, gathers x, multiplies and reduces each actual-VL
chunk into a scalar sum. ei64 widening handles byte offsets exceeding ei32.
The reduction order is implementation-dependent and can differ from scalar.
FP32 uses e32,m2 with u32,m2 indices; FP64 uses e64,m2 with u32,m1 indices, matching
lane counts. Reduction seed/configuration overhead makes short rows a likely
limitation; no native speedup is assumed.

SpMM holds an entire actual-VL RHS tile in vector registers while streaming all
contributing B rows using unit-stride loads and vfmacc.vf. It stores C once per
tile, eliminating repeated accumulator loads/stores across the sparse row.
FP32/FP64 use LMUL=2 and advance by returned VL, including RHS tails. There is
no scratch allocation in either raw executor. Sparse-row and RHS tiling tradeoffs
still require native hardware measurement. FP64 needs the full standard V/D
capabilities implied by RV64GCV; no BF16/FP16 instructions are assumed.
