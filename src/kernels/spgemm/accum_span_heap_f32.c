/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * New row-relative compact SPA experiment. Previous window/heap kernels remain
 * unchanged; choose by structural span, independent of value cancellation. */
#include <string.h>
#include "../../core/kernel_registry.h"
void rvsp_span_heap_numeric_f32(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    rvsp_csr_matrix_t *c, void *workspace, size_t capacity)
{
    const float *av = a->values, *bv = b->values;
    float *cv = c->values, *acc = workspace;
    for (int32_t r = 0; r < a->rows; ++r) {
        int32_t first = c->row_ptr[r], stop = c->row_ptr[r + 1];
        if (first == stop) continue;
        int32_t base = c->col_idx[first];
        int64_t span = (int64_t)c->col_idx[stop - 1] - base + 1;
        if ((uint64_t)span > capacity) {
            rvsp_csr_matrix_t ar = *a, cr = *c;
            ar.rows = cr.rows = 1; ar.row_ptr += r; cr.row_ptr += r;
            rvsp_heap_numeric_f32(&ar, b, &cr, workspace, 0);
            continue;
        }
        memset(acc, 0, (size_t)span * sizeof(float));
        for (int32_t ap = a->row_ptr[r]; ap < a->row_ptr[r + 1]; ++ap) {
            int32_t k = a->col_idx[ap];
            for (int32_t bp = b->row_ptr[k]; bp < b->row_ptr[k + 1]; ++bp)
                acc[b->col_idx[bp] - base] += av[ap] * bv[bp];
        }
        for (int32_t p = first; p < stop; ++p) cv[p] = acc[c->col_idx[p] - base];
    }
}
