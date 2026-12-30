/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
int main(void)
{
    int32_t rp[] = {0, 1}, ci[] = {0}, cr[2], cc[1];
    float val[] = {3}, cv[1];
    rvsp_csr_matrix_t a = {1, 1, 1, rp, ci, val, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t c = {1, 1, 1, cr, cc, cv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    for (size_t i = 0; i < rvsp_spgemm_kernel_count(); ++i) {
        rvsp_spgemm_algo_t algo = rvsp_spgemm_kernel_info(i)->algorithm;
        if (rvsp_spgemm_kernel_info(i)->dtype != RVSP_DTYPE_FP32) continue;
        if (!rvsp_spgemm_kernel_available(algo)) continue;
        rvsp_spgemm_descr_t d;
        OK(rvsp_spgemm_descr_create(&d)); OK(rvsp_spgemm_set_algo(d, algo));
        OK(rvsp_spgemm_set_workspace_limit(d, 0));
        size_t bytes; int32_t nnz;
        CHECK(rvsp_spgemm_work_estimation(d, &a, &a, &bytes, &nnz)
              == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
        OK(rvsp_spgemm_set_workspace_limit(d, SIZE_MAX));
        OK(rvsp_spgemm_work_estimation(d, &a, &a, &bytes, &nnz));
        CHECK(bytes > 0 && nnz == 1);
        CHECK(rvsp_spgemm_set_workspace_limit(d, 0) == RVSP_ERROR_INVALID_ARGUMENT);
        unsigned char *ws = malloc(bytes + 16); CHECK(ws);
        cr[0] = -99;
        CHECK(rvsp_spgemm_compute_checked(d, &a, &a, &c, ws, bytes - 1)
              == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
        CHECK(cr[0] == -99);
        CHECK(rvsp_spgemm_compute_checked(d, &a, &a, &c, ws + 1, bytes)
              == RVSP_ERROR_INVALID_ARGUMENT);
        memset(ws, 0xa5, bytes + 16);
        OK(rvsp_spgemm_compute_checked(d, &a, &a, &c, ws, bytes));
        CHECK(cv[0] == 9);
        for (size_t p = bytes; p < bytes + 16; ++p) CHECK(ws[p] == 0xa5);
        free(ws); rvsp_spgemm_descr_destroy(d);
    }
    puts("Workspace budget, alignment, bounds and canaries: PASS");
    return 0;
}
