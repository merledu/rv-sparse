/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse.h"
#include "test_helpers.h"

int main(void)
{
    int32_t rp[] = {0, 2}, ci[] = {0, 1};
    float av[] = {2, 3};
    rvsp_csr_matrix_t A = {1, 2, 2, rp, ci, av,
                           RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    OK(rvsp_csr_validate_canonical(&A));
    ci[1] = 0;
    OK(rvsp_csr_validate(&A)); /* Basic validation retains its old meaning. */
    CHECK(rvsp_csr_validate_canonical(&A) == RVSP_ERROR_INVALID_CSR);
    ci[0] = 1;
    CHECK(rvsp_csr_validate_canonical(&A) == RVSP_ERROR_INVALID_CSR);
    ci[0] = 0; ci[1] = 1;
    rp[1] = 3; /* Reject before reading beyond col_idx. */
    CHECK(rvsp_csr_validate_canonical(&A) == RVSP_ERROR_INVALID_CSR);
    rp[1] = 2;

    int32_t brp[] = {0, 0, 0};
    rvsp_csr_matrix_t B, C;
    OK(rvsp_csr_create(&B, 2, 3, 0, brp, NULL, NULL, RVSP_DTYPE_FP32));
    OK(rvsp_spgemm_csr(&A, &B, &C, NULL));
    CHECK(C.nnz == 0 && C.row_ptr[1] == 0);
    rvsp_csr_destroy(&C);
    CHECK(rvsp_spgemm_csr(&A, &B, &A, NULL) == RVSP_ERROR_INVALID_ARGUMENT);

    rvsp_spgemm_descr_t d;
    OK(rvsp_spgemm_descr_create(&d));
    size_t bytes;
    int32_t nnz;
    ci[1] = 0;
    CHECK(rvsp_spgemm_work_estimation(d, &A, &B, &bytes, &nnz)
          == RVSP_ERROR_INVALID_CSR);
    ci[1] = 1;
    OK(rvsp_spgemm_work_estimation(d, &A, &B, &bytes, &nnz));
    void *ws = malloc(bytes);
    int32_t crp[2];
    C = (rvsp_csr_matrix_t){1, 3, 0, crp, NULL, NULL,
                            RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    OK(rvsp_spgemm_compute(d, &A, &B, &C, ws));
    free(ws);
    rvsp_spgemm_descr_destroy(d);

    int32_t zero[] = {0};
    OK(rvsp_csr_create(&A, 0, 2, 0, zero, NULL, NULL, RVSP_DTYPE_FP32));
    OK(rvsp_spgemm_csr(&A, &B, &C, NULL));
    CHECK(C.rows == 0 && C.nnz == 0 && C.row_ptr[0] == 0);
    rvsp_csr_destroy(&C);

    /* Empty structural work with enormous column extent needs no dense scratch. */
    A = (rvsp_csr_matrix_t){1, 2, 2, rp, ci, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    B.cols = INT32_MAX;
    OK(rvsp_spgemm_descr_create(&d));
    OK(rvsp_spgemm_set_workspace_limit(d, sizeof(float)));
    OK(rvsp_spgemm_work_estimation(d, &A, &B, &bytes, &nnz));
    CHECK(bytes == sizeof(float) && nnz == 0);
    ws = malloc(bytes); CHECK(ws);
    C = (rvsp_csr_matrix_t){1, INT32_MAX, 0, crp, NULL, NULL,
                            RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    OK(rvsp_spgemm_compute_checked(d, &A, &B, &C, ws, bytes));
    CHECK(crp[0] == 0 && crp[1] == 0);
    free(ws); rvsp_spgemm_descr_destroy(d);
    puts("CSR contracts: PASS");
    return 0;
}
