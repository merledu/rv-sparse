/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ri[40], ci[40]; float v[40];
    for (int i = 0; i < 40; ++i) { ri[i] = (i * 3) % 7; ci[i] = (i * 7) % 11; v[i] = (float)(i % 5); }
    rvsp_csr_matrix_t a;
    OK(rvsp_coo_to_csr(7, 11, 40, ri, ci, v, RVSP_DTYPE_FP32, &a));
    for (int br = 1; br <= 4; ++br) for (int bc = 1; bc <= 5; ++bc) {
        rvsp_bsr_matrix_t b; rvsp_csr_matrix_t back;
        OK(rvsp_csr_to_bsr(&a, br, bc, &b)); OK(rvsp_bsr_validate(&b));
        OK(rvsp_bsr_to_csr(&b, &back));
        CHECK(back.nnz == a.nnz && !memcmp(back.row_ptr, a.row_ptr, 8 * sizeof(int32_t)));
        CHECK(!memcmp(back.col_idx, a.col_idx, (size_t)a.nnz * sizeof(int32_t)));
        CHECK(!memcmp(back.values, a.values, (size_t)a.nnz * sizeof(float)));
        rvsp_csr_destroy(&back); rvsp_bsr_destroy(&b);
    }
    rvsp_bsr_matrix_t b;
    CHECK(rvsp_csr_to_bsr(&a, 0, 2, &b) == RVSP_ERROR_INVALID_ARGUMENT);
#if SIZE_MAX == UINT32_MAX
    CHECK(rvsp_csr_to_bsr(&a, INT32_MAX, 3, &b) == RVSP_ERROR_INDEX_OVERFLOW);
#endif
    rvsp_csr_destroy(&a);
    puts("Rectangular BSR exact round trips and edge padding: PASS");
    return 0;
}
