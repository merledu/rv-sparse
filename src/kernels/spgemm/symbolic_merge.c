/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Sorted multiway union. Scratch depends on A's fan-in, never on B.cols. */
#include <limits.h>
#include <stdlib.h>
#include "../../core/kernel_registry.h"
#include "sparse_accum.h"

rvsp_status_t rvsp_merge_symbolic(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, int32_t **rows_out, int32_t **cols_out,
    int64_t **ops_out, int32_t *max_row_out)
{
    int32_t max_fan = 1;
    for (int32_t r = 0; r < A->rows; ++r)
        if (A->row_ptr[r + 1] - A->row_ptr[r] > max_fan)
            max_fan = A->row_ptr[r + 1] - A->row_ptr[r];
    if ((size_t)max_fan > SIZE_MAX / sizeof(rvsp_heap_node_t) ||
        (size_t)A->rows + 1 > SIZE_MAX / sizeof(int64_t))
        return RVSP_ERROR_ALLOCATION_FAILED;
    rvsp_heap_node_t *heap = malloc((size_t)max_fan * sizeof(*heap));
    int32_t *rp = calloc((size_t)A->rows + 1, sizeof(*rp));
    int64_t *ops = calloc((size_t)A->rows + 1, sizeof(*ops));
    size_t capacity = 16, count = 0;
    int32_t *ci = malloc(capacity * sizeof(*ci));
    rvsp_status_t status = RVSP_ERROR_ALLOCATION_FAILED;
    if (!heap || !rp || !ops || !ci)
        goto fail;
    int32_t max_row = 0;
    for (int32_t r = 0; r < A->rows; ++r) {
        int32_t n = 0;
        for (int32_t ap = A->row_ptr[r]; ap < A->row_ptr[r + 1]; ++ap) {
            const int32_t k = A->col_idx[ap];
            const int32_t start = B->row_ptr[k], end = B->row_ptr[k + 1];
            ops[r] += (int64_t)end - start;
            if (start < end)
                heap[n++] = (rvsp_heap_node_t){B->col_idx[start], start, end, ap};
        }
        for (int32_t h = n / 2; h > 0; --h)
            rvsp_heap_down(heap, n, h - 1);
        int32_t prev = -1;
        while (n) {
            rvsp_heap_node_t top = heap[0];
            if (top.col != prev) {
                if (count == INT32_MAX) {
                    status = RVSP_ERROR_INDEX_OVERFLOW;
                    goto fail;
                }
                if (count == capacity) {
                    size_t next = capacity <= (size_t)INT32_MAX / 2
                                  ? capacity * 2 : (size_t)INT32_MAX;
                    if (next > SIZE_MAX / sizeof(*ci))
                        goto fail;
                    int32_t *grown = realloc(ci, next * sizeof(*ci));
                    if (!grown)
                        goto fail;
                    ci = grown; capacity = next;
                }
                ci[count++] = top.col;
                prev = top.col;
            }
            if (++top.pos < top.end) {
                top.col = B->col_idx[top.pos]; heap[0] = top;
            } else {
                heap[0] = heap[--n];
            }
            if (n) rvsp_heap_down(heap, n, 0);
        }
        rp[r + 1] = (int32_t)count;
        if (rp[r + 1] - rp[r] > max_row)
            max_row = rp[r + 1] - rp[r];
    }
    free(heap);
    *rows_out = rp; *cols_out = ci; *ops_out = ops; *max_row_out = max_row;
    return RVSP_SUCCESS;
fail:
    free(heap); free(rp); free(ops); free(ci);
    return status;
}
