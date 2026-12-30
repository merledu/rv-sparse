/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Bounded, reusable open-addressed numeric hash accumulator. */
#include <string.h>
#include "../../core/kernel_registry.h"
#include "sparse_accum.h"

size_t rvsp_hash_capacity(int32_t max_row)
{
    size_t cap = 2;
    if (max_row < 0 || (size_t)max_row > SIZE_MAX / 2) return 0;
    while (cap / 2 < (size_t)max_row) {
        if (cap > SIZE_MAX / 2) return 0;
        cap *= 2;
    }
    return cap <= SIZE_MAX / (sizeof(int32_t) + sizeof(float)) ? cap : 0;
}

void rvsp_hash_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t cap)
{
    int32_t *keys = workspace;
    float *values = (float *)(keys + cap);
    const size_t mask = cap - 1;
    const float *av = A->values, *bv = B->values;
    float *cv = C->values;
    memset(keys, 0xff, cap * sizeof(*keys));
    for (int32_t row = 0; row < A->rows; ++row) {
        for (int32_t ap = A->row_ptr[row]; ap < A->row_ptr[row + 1]; ++ap) {
            int32_t k = A->col_idx[ap];
            for (int32_t bp = B->row_ptr[k]; bp < B->row_ptr[k + 1]; ++bp) {
                const int32_t col = B->col_idx[bp];
                const size_t slot = rvsp_hash_find(keys, mask, col);
                if (keys[slot] == -1) { keys[slot] = col; values[slot] = 0.0f; }
                values[slot] += av[ap] * bv[bp];
            }
        }
        /* Drain all values before clearing collision chains. */
        for (int32_t p = C->row_ptr[row]; p < C->row_ptr[row + 1]; ++p)
            cv[p] = values[rvsp_hash_find(keys, mask, C->col_idx[p])];
        for (int32_t p = C->row_ptr[row]; p < C->row_ptr[row + 1]; ++p) {
            const int32_t col = C->col_idx[p];
            size_t slot = rvsp_hash_slot(col, mask);
            /* Deletion leaves holes; find this exact known key without an
             * early stop. The immutable symbolic plan guarantees it exists. */
            while (keys[slot] != col) slot = (slot + 1) & mask;
            keys[slot] = -1;
        }
    }
}
