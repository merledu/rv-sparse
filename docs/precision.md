# Numerical precision and reproducibility

| Path | Input | Accumulation / output | Availability |
| --- | --- | --- | --- |
| Dense SPA, hash, heap, VLA hybrids | FP32 | FP32 / FP32 | Scalar or RV64GCV as registered |
| New reusable hash (ID 10) | FP64 | FP64 / FP64 | Scalar C11, no vector precision assumption |
| Historical one-shot FP64 scalar | FP64 | FP64 / FP64 | Preserved legacy implementation |
| Historical one-shot INT8 | INT8 | INT32 output | See overflow contract below |
| BF16, FP16, INT32 input compute | — | — | No new compute implementation; unsupported |

Select `RVSP_SPGEMM_ALGO_HASH_F64` for a reusable FP64 descriptor. One-shot
`RVSP_BACKEND_HASH` accepts FP32/FP64; `RVSP_BACKEND_AUTO` is precision-aware
and selects the reusable hash for FP64. Explicit old scalar FP64 selection
continues to use the legacy path, preserving its numerical-zero pruning.
Modern symbolic plans retain structural zeros and support empty shapes.

FP64 hash uses the shared sorted symbolic union and probing routines, with
12*capacity bytes of numeric scratch and 8-byte workspace alignment. Capacity
is a power of two >= 2, so the int32 key region ends at a double-aligned address.
Repeated computes change values without repeating structural work.

Addition order and FMA contraction can change last bits. No bitwise equivalence
is promised between scalar, vector or compiler configurations. Hash updates
preserve the original per-column order of A contributions; heap breaks equal
column ties by A position. Tests use exact integer structure and appropriate
floating-point tolerances. Explicit zero times infinity/NaN follows C/IEEE
floating-point behavior; format padding is not a stored structural entry.

Converters that only transpose/reorder storage copy declared element widths.
COO duplicate summation is implemented for FP32/FP64 only. Copying BF16 storage
does not imply native BF16 arithmetic or ISA availability.

The logical SPA traffic model adapts value widths: `(4+3v)*P + (12+v)*nnz(A)
+ (4+v)*Z + 4*(M+1)`, with v=4 or 8. It remains a logical SPA model, not actual
hash traffic or measured memory bandwidth.

## INT8 overflow contract

INT8 support is inherited from the original one-shot kernels. Widened scalar
accumulation and explicit output-range validation are tracked as correctness
requirements; callers must never infer saturating or modular arithmetic.
Reduced precision RVV kernels need separate feature detection and validation
before being exposed as new implementations.
