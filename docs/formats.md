# Sparse formats and conversion contracts

Include `rv_sparse_formats.h`. Converters allocate owned output and leave the
output descriptor untouched on failure. Supply a vacant output; destroy an old
owned object before reusing its descriptor. Arrays must not overlap outputs.
Input CSR must be canonical. Explicit zeros are retained by modern converters.

| Format | Layout / intended workload | Conversion and overhead |
| --- | --- | --- |
| CSR | Sorted rows; first-class SpGEMM, SpMV, SpMM | 4*(rows+1+nnz) index bytes, plus values |
| COO import | Arbitrary coordinates, FP32/FP64 | O(nnz log nnz) sorting by row/column/original ordinal; sums duplicates in original order |
| CSC | Sorted columns; transpose and column-oriented access | CSR<->CSC O(rows+cols+nnz), O(cols) cursor scratch |
| Rectangular BSR | Row-major dense br*bc blocks for block sparsity | O(nnz log nnz) block-key construction, then binary lookup; storage grows with filled blocks |
| SELL-C-sigma | Column-major within slices, row sorting within sigma windows | O(rows log sigma + padded slots); variable C and sigma, reversible row permutation |
| ELL | Unpermuted one-slice SELL instance | Height=max(rows,1); rows*maximum-row-length padded entries |

CSC and transpose copy all declared value widths, including INT8/INT32/BF16
storage; this does not add computation in those types. COO arithmetic is only
FP32/FP64. BSR, SELL and ELL conversion/execution currently use FP32.

## BSR details

Block dimensions are independent positive integers; rectangular edges are zero
padded. A packed structural bitmap (one bit per block entry) preserves exact CSR
structure, including stored zeros, and avoids treating padding as multiplication
by zero when an input vector contains NaN/Inf. `present == NULL` represents a
borrowed fully populated block matrix. Metadata includes `value_count`.
Payload is 4*(block_rows_count+1+nnzb) index bytes, 4*value_count value bytes and
ceil(value_count/8) bitmap bytes, excluding descriptor and allocator overhead.
Round trips preserve canonical columns and numerical bit patterns. Excessive
padding can outweigh index savings; no universal block size is recommended.

## SELL and ELL details

sigma=0 preserves row order. Otherwise sigma >= C and is a multiple of C;
each window sorts descending row lengths with original row ID as a tie breaker.
Slice pointers are size_t. Every slot is `slice_ptr[s] + position*C + lane`.
Padding columns are -1 and values zero. `row_ids` maps sorted rows back to user
order; `row_nnz` distinguishes stored zeros from padding. The final slice can
have fewer real lanes. SpMV returns output in the original row order.

Value/index payload is 8*slot_count bytes, plus 8*rows row ID/length bytes,
4*nslices width bytes and sizeof(size_t)*(nslices+1) pointer bytes. Measure
`slot_count/max(nnz,1)` before adopting a slice height. Conversions are not free:
measure setup time and memory separately, and amortize them over actual reuse.

HYB, DIA, CSR5 and bitmap/hypersparse research formats are deferred until a
workload demonstrates an advantage over these complete implementations.
