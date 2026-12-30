/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Numeric multiway merge, ordered by (column, A position). */
#include "../../core/kernel_registry.h"
#include "sparse_accum.h"

size_t rvsp_heap_workspace_bytes(int32_t max_fan)
{
    size_t n = (size_t)(max_fan > 0 ? max_fan : 1);
    return n <= SIZE_MAX / sizeof(rvsp_heap_node_t) ? n * sizeof(rvsp_heap_node_t) : 0;
}

void rvsp_heap_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity)
{
    (void)capacity; /* Inspector sized this buffer for the maximum A row. */
    rvsp_heap_node_t *heap = workspace;
    const float *av = A->values, *bv = B->values;
    float *cv = C->values;
    for (int32_t row = 0; row < A->rows; ++row) {
        int32_t n = 0;
        for (int32_t ap = A->row_ptr[row]; ap < A->row_ptr[row + 1]; ++ap) {
            const int32_t k = A->col_idx[ap];
            const int32_t start = B->row_ptr[k], end = B->row_ptr[k + 1];
            if (start < end)
                heap[n++] = (rvsp_heap_node_t){B->col_idx[start], start, end, ap};
        }
        for (int32_t h = n / 2; h > 0; --h)
            rvsp_heap_down(heap, n, h - 1);
        int32_t out = C->row_ptr[row], last = -1;
        float sum = 0.0f;
        while (n) {
            rvsp_heap_node_t top = heap[0];
            if (top.col != last) {
                if (last >= 0) cv[out++] = sum;
                last = top.col; sum = 0.0f;
            }
            sum += av[top.ap] * bv[top.pos];
            if (++top.pos < top.end) {
                top.col = B->col_idx[top.pos]; heap[0] = top;
            } else {
                heap[0] = heap[--n];
            }
            if (n) rvsp_heap_down(heap, n, 0);
        }
        if (last >= 0) cv[out] = sum;
    }
}
