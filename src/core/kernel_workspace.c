/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Registry-owned workspace contracts. New sparse executors must supply one. */
#include "kernel_registry.h"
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
