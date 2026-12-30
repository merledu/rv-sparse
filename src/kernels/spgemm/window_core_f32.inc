/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Generate locality with monotone B-row cursors, without expanding products.
 * Canonical C columns identify occupied windows; empty coordinate gaps cost
 * no window sweep. Each referenced B entry is consumed exactly once per A row.
 * The caller supplies min(N,4096) FP32 slots plus max_fan int32 cursors. */
void RVSP_WINDOW_NAME(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    rvsp_csr_matrix_t *c, void *workspace, size_t width)
{
    float *acc = workspace, *cv = c->values;
    int32_t *cursor = (int32_t *)(acc + width);
    const float *av = a->values, *bv = b->values;
    for (int32_t r = 0; r < a->rows; ++r) {
        int32_t first = a->row_ptr[r], stop = a->row_ptr[r + 1];
        for (int32_t ap = first; ap < stop; ++ap)
            cursor[ap - first] = b->row_ptr[a->col_idx[ap]];
        for (int32_t cp = c->row_ptr[r]; cp < c->row_ptr[r + 1];) {
            int32_t base = (c->col_idx[cp] / (int32_t)width) * (int32_t)width;
            int64_t high = (int64_t)base + (int64_t)width;
            int32_t last = cp;
            while (last < c->row_ptr[r + 1] && (int64_t)c->col_idx[last] < high) {
                acc[c->col_idx[last] - base] = 0.0f;
                ++last;
            }
            for (int32_t ap = first; ap < stop; ++ap) {
                int32_t begin = cursor[ap - first], end = begin;
                int32_t limit = b->row_ptr[a->col_idx[ap] + 1];
                while (end < limit && (int64_t)b->col_idx[end] < high) ++end;
                window_span(av[ap], begin, end, b->col_idx, bv, base, acc);
                cursor[ap - first] = end;
            }
            for (; cp < last; ++cp) cv[cp] = acc[c->col_idx[cp] - base];
        }
    }
}
