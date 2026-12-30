/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * FP64 hash executor shares canonical symbolic plans and probing with FP32. */
#include <string.h>
#include "../../core/kernel_registry.h"
#include "sparse_accum.h"
void rvsp_hash_numeric_f64(const rvsp_csr_matrix_t *a,
    const rvsp_csr_matrix_t *b, rvsp_csr_matrix_t *c, void *workspace, size_t cap)
{
    int32_t *keys = workspace;
    /* cap >= 2 and is a power of two, so the value region is 8-byte aligned. */
    double *values = (double *)(keys + cap);
    const size_t mask = cap - 1;
    const double *av = a->values, *bv = b->values;
    double *cv = c->values;
    memset(keys, 0xff, cap * sizeof(*keys));
    for (int32_t row = 0; row < a->rows; ++row) {
        for (int32_t ap = a->row_ptr[row]; ap < a->row_ptr[row + 1]; ++ap) {
            int32_t k = a->col_idx[ap];
            for (int32_t bp = b->row_ptr[k]; bp < b->row_ptr[k + 1]; ++bp) {
                int32_t col = b->col_idx[bp];
                size_t slot = rvsp_hash_find(keys, mask, col);
                if (keys[slot] == -1) { keys[slot] = col; values[slot] = 0.0; }
                values[slot] += av[ap] * bv[bp];
            }
        }
        for (int32_t p = c->row_ptr[row]; p < c->row_ptr[row + 1]; ++p)
            cv[p] = values[rvsp_hash_find(keys, mask, c->col_idx[p])];
        for (int32_t p = c->row_ptr[row]; p < c->row_ptr[row + 1]; ++p) {
            int32_t col = c->col_idx[p]; size_t slot = rvsp_hash_slot(col, mask);
            while (keys[slot] != col) slot = (slot + 1) & mask;
            keys[slot] = -1;
        }
    }
}
