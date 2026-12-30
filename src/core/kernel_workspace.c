/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Registry-owned workspace contracts. New sparse executors must supply one. */
#include "kernel_registry.h"
rvsp_status_t rvsp_span_heap_workspace(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const int32_t *crp, int32_t max_row, size_t *bytes, size_t *capacity)
{
    (void)crp; (void)max_row;
    *capacity = 4096; *bytes = sizeof(float);
    for (int32_t r = 0; r < a->rows; ++r) {
        int32_t low = INT32_MAX, high = -1;
        for (int32_t ap = a->row_ptr[r]; ap < a->row_ptr[r + 1]; ++ap) {
            int32_t k = a->col_idx[ap], first = b->row_ptr[k], stop = b->row_ptr[k + 1];
            if (first == stop) continue;
            if (b->col_idx[first] < low) low = b->col_idx[first];
            if (b->col_idx[stop - 1] > high) high = b->col_idx[stop - 1];
        }
        if (high < 0) continue;
        int64_t span = (int64_t)high - low + 1;
        size_t need = span <= 4096 ? (size_t)span * sizeof(float) :
            rvsp_heap_workspace_bytes(a->row_ptr[r + 1] - a->row_ptr[r]);
        if (!need || need > (size_t)PTRDIFF_MAX) return RVSP_ERROR_INDEX_OVERFLOW;
        if (need > *bytes) *bytes = need;
    }
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_window_workspace(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const int32_t *crp, int32_t max_row, size_t *bytes, size_t *capacity)
{
    (void)crp; (void)max_row;
    size_t fan = 0;
    for (int32_t r = 0; r < a->rows; ++r) {
        size_t n = (size_t)(a->row_ptr[r + 1] - a->row_ptr[r]);
        if (n > fan) fan = n;
    }
    *capacity = b->cols > 0 && b->cols < 4096 ? (size_t)b->cols : 4096;
    if (fan > (size_t)PTRDIFF_MAX / sizeof(int32_t) - *capacity)
        return RVSP_ERROR_INDEX_OVERFLOW;
    *bytes = (*capacity + fan) * sizeof(int32_t);
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_hash_workspace(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const int32_t *crp, int32_t max_row, size_t *bytes, size_t *capacity)
{
    (void)a; (void)crp;
    *capacity = rvsp_hash_capacity(max_row);
    size_t element = sizeof(int32_t) + (b->dtype == RVSP_DTYPE_FP64 ? sizeof(double) : sizeof(float));
    if (!*capacity || *capacity > SIZE_MAX / element) return RVSP_ERROR_INDEX_OVERFLOW;
    *bytes = *capacity * element;
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_heap_workspace(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const int32_t *crp, int32_t max_row, size_t *bytes, size_t *capacity)
{
    (void)b; (void)crp; (void)max_row;
    int32_t fan = 0;
    for (int32_t r = 0; r < a->rows; ++r)
        if (a->row_ptr[r + 1] - a->row_ptr[r] > fan) fan = a->row_ptr[r + 1] - a->row_ptr[r];
    *capacity = (size_t)fan; *bytes = rvsp_heap_workspace_bytes(fan);
    return *bytes ? RVSP_SUCCESS : RVSP_ERROR_INDEX_OVERFLOW;
}
rvsp_status_t rvsp_row_auto_workspace(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const int32_t *crp, int32_t max_row, size_t *bytes, size_t *capacity)
{
    (void)b; (void)max_row;
    *capacity = 0; *bytes = rvsp_row_auto_workspace_bytes(a, crp);
    return *bytes ? RVSP_SUCCESS : RVSP_ERROR_INDEX_OVERFLOW;
}
