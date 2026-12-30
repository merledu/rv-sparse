/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "test_helpers.h"
static void compare(const rvsp_csr_matrix_t *a, rvsp_sell_matrix_t *s)
{
    rvsp_csr_matrix_t b;
    OK(rvsp_sell_validate(s)); OK(rvsp_sell_to_csr(s, &b));
    CHECK(a->nnz == b.nnz && !memcmp(a->row_ptr, b.row_ptr, ((size_t)a->rows + 1) * sizeof(int32_t)));
    CHECK(!memcmp(a->col_idx, b.col_idx, (size_t)a->nnz * sizeof(int32_t)));
    CHECK(!memcmp(a->values, b.values, (size_t)a->nnz * sizeof(float)));
    rvsp_csr_destroy(&b); rvsp_sell_destroy(s);
}
int main(void)
{
    int32_t ri[40], ci[40]; float v[40];
    for (int i = 0; i < 40; ++i) { ri[i] = i % 7; ci[i] = (i * 3) % 13; v[i] = (float)(i % 5); }
    rvsp_csr_matrix_t a; rvsp_sell_matrix_t s;
    OK(rvsp_coo_to_csr(9, 13, 40, ri, ci, v, RVSP_DTYPE_FP32, &a));
    for (int h = 1; h <= 8; ++h) {
        OK(rvsp_csr_to_sell(&a, h, 0, &s)); compare(&a, &s);
        OK(rvsp_csr_to_sell(&a, h, h * 2, &s)); compare(&a, &s);
    }
    OK(rvsp_csr_to_ell(&a, &s)); CHECK(s.nslices == 1); compare(&a, &s);
    CHECK(rvsp_csr_to_sell(&a, 4, 3, &s) == RVSP_ERROR_INVALID_ARGUMENT);
    rvsp_csr_destroy(&a);
    puts("SELL-C-sigma, row permutations, tails and ELL: PASS");
    return 0;
}
