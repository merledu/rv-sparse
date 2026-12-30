/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Separate hash experiment: avalanche high index bits into bucket low bits. */
#include <string.h>
#include "../../core/kernel_registry.h"

static inline size_t mixed_slot(int32_t col, size_t mask)
{
    uint32_t h = (uint32_t)col;
    h ^= h >> 16; h *= UINT32_C(0x7feb352d);
    h ^= h >> 15; h *= UINT32_C(0x846ca68b);
    h ^= h >> 16;
    return (size_t)h & mask;
}
static inline size_t find(const int32_t *keys, size_t mask, int32_t col)
{
    size_t slot = mixed_slot(col, mask);
    while (keys[slot] != -1 && keys[slot] != col) slot = (slot + 1) & mask;
    return slot;
}
void rvsp_hash_mix_numeric_f32(const rvsp_csr_matrix_t *a,
    const rvsp_csr_matrix_t *b, rvsp_csr_matrix_t *c, void *workspace, size_t cap)
{
    int32_t *keys = workspace;
    float *values = (float *)(keys + cap), *cv = c->values;
    const float *av = a->values, *bv = b->values;
    const size_t mask = cap - 1;
    memset(keys, 0xff, cap * sizeof(*keys));
    for (int32_t r = 0; r < a->rows; ++r) {
        for (int32_t ap = a->row_ptr[r]; ap < a->row_ptr[r + 1]; ++ap) {
            int32_t k = a->col_idx[ap];
            for (int32_t bp = b->row_ptr[k]; bp < b->row_ptr[k + 1]; ++bp) {
                int32_t col = b->col_idx[bp]; size_t slot = find(keys, mask, col);
                if (keys[slot] == -1) { keys[slot] = col; values[slot] = 0; }
                values[slot] += av[ap] * bv[bp];
            }
        }
        for (int32_t p = c->row_ptr[r]; p < c->row_ptr[r + 1]; ++p)
            cv[p] = values[find(keys, mask, c->col_idx[p])];
        /* Drain before deleting; known-key probing crosses deletion holes. */
        for (int32_t p = c->row_ptr[r]; p < c->row_ptr[r + 1]; ++p) {
            int32_t col = c->col_idx[p]; size_t slot = mixed_slot(col, mask);
            while (keys[slot] != col) slot = (slot + 1) & mask;
            keys[slot] = -1;
        }
    }
}
