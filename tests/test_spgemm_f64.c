/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_formats.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ar[] = {0, 0, 1, 2}, ac[] = {0, 2, 1, 3};
    int32_t br[] = {0, 1, 2, 3}, bc[] = {1, 0, 1, 0};
    double av[] = {1.0000000001, -2, 3, 4}, bv[] = {2, -1, 1, 0.5};
    rvsp_csr_matrix_t a, b, c;
    OK(rvsp_coo_to_csr(3, 4, 4, ar, ac, av, RVSP_DTYPE_FP64, &a));
    OK(rvsp_coo_to_csr(4, 2, 4, br, bc, bv, RVSP_DTYPE_FP64, &b));
    rvsp_spgemm_options_t opts = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP64, RVSP_DTYPE_FP64};
    OK(rvsp_spgemm_csr(&a, &b, &c, &opts));
    CHECK(c.dtype == RVSP_DTYPE_FP64 && c.nnz == 3);
    CHECK(fabs(((double *)c.values)[0] - 2e-10) < 1e-15);
    CHECK(((double *)c.values)[1] == -3 && ((double *)c.values)[2] == 2);
    rvsp_csr_destroy(&c);
    rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
    OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_HASH_F64));
    size_t bytes; int32_t nnz;
    OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    int32_t crp[4], cci[3]; double cv[3];
    c = (rvsp_csr_matrix_t){3, 2, 3, crp, cci, cv, RVSP_DTYPE_FP64, RVSP_FORMAT_CSR, 0};
    void *ws = malloc(bytes); CHECK(ws);
    OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
    OK(rvsp_spgemm_bind_output(d, &c));
    ((double *)a.values)[0] *= 2;
    OK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes));
    CHECK(fabs(cv[0] - 2.0000000004) < 1e-14);
    free(ws); rvsp_spgemm_descr_destroy(d);
    opts.backend = RVSP_BACKEND_AUTO;
    OK(rvsp_spgemm_csr(&a, &b, &c, &opts)); rvsp_csr_destroy(&c);
    rvsp_csr_destroy(&a); rvsp_csr_destroy(&b);
    int32_t empty[] = {0, 0};
    a = (rvsp_csr_matrix_t){1, 0, 0, empty, NULL, NULL, RVSP_DTYPE_FP64, RVSP_FORMAT_CSR, 0};
    b = (rvsp_csr_matrix_t){0, 7, 0, empty, NULL, NULL, RVSP_DTYPE_FP64, RVSP_FORMAT_CSR, 0};
    OK(rvsp_spgemm_csr(&a, &b, &c, &opts));
    CHECK(c.rows == 1 && c.cols == 7 && c.nnz == 0 && c.row_ptr[1] == 0);
    rvsp_csr_destroy(&c);
    puts("FP64 reusable hash and precision-aware dispatch: PASS");
    return 0;
}
