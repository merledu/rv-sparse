/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Row-local choice of bounded heap vs hash; no dense column workspace. */
#include "../../core/kernel_registry.h"
size_t rvsp_row_auto_workspace_bytes(const rvsp_csr_matrix_t *a, const int32_t *crp)
{
    size_t bytes = 16;
    for (int32_t r = 0; r < a->rows; ++r) {
        int32_t fan = a->row_ptr[r + 1] - a->row_ptr[r];
        int32_t output = crp[r + 1] - crp[r];
        size_t row_bytes = fan <= 4 ? rvsp_heap_workspace_bytes(fan)
            : rvsp_hash_capacity(output) * (sizeof(int32_t) + sizeof(float));
        if (!row_bytes) return 0;
        if (row_bytes > bytes) bytes = row_bytes;
    }
    return bytes;
}
void rvsp_row_auto_numeric_f32(const rvsp_csr_matrix_t *a,
    const rvsp_csr_matrix_t *b, rvsp_csr_matrix_t *c, void *workspace, size_t capacity)
{
    (void)capacity;
    for (int32_t r = 0; r < a->rows; ++r) {
        if (c->row_ptr[r] == c->row_ptr[r + 1]) continue;
        int32_t fan = a->row_ptr[r + 1] - a->row_ptr[r];
        rvsp_csr_matrix_t ar = *a, cr = *c;
        ar.rows = cr.rows = 1; ar.row_ptr += r; cr.row_ptr += r;
        if (fan <= 4) rvsp_heap_numeric_f32(&ar, b, &cr, workspace, (size_t)fan);
        else rvsp_hash_numeric_f32(&ar, b, &cr, workspace,
            rvsp_hash_capacity(c->row_ptr[r + 1] - c->row_ptr[r]));
    }
}
