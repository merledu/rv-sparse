/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ri[] = {2, 0, 2, 0, 1}, ci[] = {3, 2, 3, 1, 0};
    float v[] = {2, 5, -2, 4, 3};
    rvsp_csr_matrix_t a, t, back;
    OK(rvsp_coo_to_csr(3, 4, 5, ri, ci, v, RVSP_DTYPE_FP32, &a));
    OK(rvsp_csr_validate_canonical(&a));
    CHECK(a.nnz == 4 && a.row_ptr[1] == 2 && a.col_idx[0] == 1);
    CHECK(((float *)a.values)[3] == 0); /* Cancellation retained. */
    OK(rvsp_csr_transpose(&a, &t));
    OK(rvsp_csr_transpose(&t, &back));
    CHECK(back.nnz == a.nnz && !memcmp(back.row_ptr, a.row_ptr, 4 * sizeof(int32_t)));
    CHECK(!memcmp(back.col_idx, a.col_idx, (size_t)a.nnz * sizeof(int32_t)));
    CHECK(!memcmp(back.values, a.values, (size_t)a.nnz * sizeof(float)));
    rvsp_csr_destroy(&back); rvsp_csr_destroy(&t);
    rvsp_csc_matrix_t c;
    OK(rvsp_csr_to_csc(&a, &c)); OK(rvsp_csc_validate(&c));
    OK(rvsp_csc_to_csr(&c, &back));
    CHECK(!memcmp(back.values, a.values, (size_t)a.nnz * sizeof(float)));
    rvsp_csr_destroy(&back); rvsp_csc_destroy(&c); rvsp_csr_destroy(&a);
    OK(rvsp_coo_to_csc(3, 4, 5, ri, ci, v, RVSP_DTYPE_FP32, &c));
    CHECK(c.nnz == 4); OK(rvsp_csc_validate(&c)); rvsp_csc_destroy(&c);
    ci[0] = 4;
    CHECK(rvsp_coo_to_csr(3, 4, 5, ri, ci, v, RVSP_DTYPE_FP32, &a) == RVSP_ERROR_INVALID_CSR);
    ci[0] = 3;
    double dv[] = {1, 2, -1, 4, 3};
    OK(rvsp_coo_to_csr(3, 4, 5, ri, ci, dv, RVSP_DTYPE_FP64, &a));
    CHECK(((double *)a.values)[3] == 0); rvsp_csr_destroy(&a);
    OK(rvsp_coo_to_csr(0, 4, 0, NULL, NULL, NULL, RVSP_DTYPE_FP32, &a));
    OK(rvsp_csr_transpose(&a, &t));
    CHECK(t.rows == 4 && t.cols == 0 && t.nnz == 0);
    rvsp_csr_destroy(&a); rvsp_csr_destroy(&t);
    puts("COO canonicalization, CSC and transpose: PASS");
    return 0;
}
