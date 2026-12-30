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

## Dynamic range validation

The numerical stress suite compares FP32/FP64 SpGEMM, SpMV and SpMM against
long-double product sums across eight orders of input magnitude. Error bounds
scale with the sum of absolute products and accumulation length, so cancellation
does not create a misleading relative-error failure. It exercises FMA/reduction
ordering, long rows, VL tails and empty rows. Products stay finite and normal;
this is not certification of every denormal or floating-point environment mode.

Modern FP32/FP64 plans support empty dimensions and NULL empty value/index
arrays. Historical scalar INT8/FP64 one-shot paths retain their older positive
dimension/non-NULL array requirements; use modern HASH/AUTO for empty FP64 work.

## INT8 overflow contract

INT8 support is inherited from the original one-shot kernels. The scalar path
now accumulates in INT64 and checks INT32 output range, returning
`RVSP_ERROR_NUMERIC_OVERFLOW` on failure. It preserves legacy zero pruning.
The old RVV prototype is exposed only when fan-in <= floor(INT32_MAX/16384)
proves its INT32 accumulator safe for all INT8 values. Larger fan-in returns
UNSUPPORTED_BACKEND; use scalar widened accumulation. Raw internal prototypes
remain research entry points with caller-enforced bounds. There is no saturating
or modular arithmetic contract.
Reduced precision RVV kernels need separate feature detection and validation
before being exposed as new implementations.

Explicit RVV requests never silently execute legacy scalar fallbacks. The
mixed-ISA library advertises modern FP32 SpGEMM vector executors; historical
INT8/FP64 vector prototypes require a separately, explicitly vector-compiled
study (the original raw benchmark supports this). Their sources and raw symbols
are preserved. On a host without usable V, every public RVV request returns
UNSUPPORTED_BACKEND, including those legacy precisions.

The historical vector helpers use ei32 byte offsets: public legacy requests
are bounded to B.cols <= 2^30 for INT8->INT32 and <= 2^29 for FP64. Their raw
entry points retain caller-enforced bounds. New FP32 VLA and FP32/FP64 SpMV
executors use ei64 when necessary; the FP64 hash has no dense byte-offset limit.
