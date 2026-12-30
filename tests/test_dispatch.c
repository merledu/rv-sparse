/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ar[] = {0, 1}, ac[] = {0}, br[] = {0, 8};
    int32_t bc[] = {0, 1, 2, 3, 4, 5, 6, 7};
    float av[] = {2}, bv[] = {1, 2, 3, 4, 5, 6, 7, 8};
    rvsp_csr_matrix_t a = {1, 1, 1, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {1, 5000, 8, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_spgemm_descr_t d;
    OK(rvsp_spgemm_descr_create(&d));
    rvsp_spgemm_stats_t stats;
    CHECK(rvsp_spgemm_get_stats(d, &stats) == RVSP_ERROR_INVALID_ARGUMENT);
    OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_AUTO));
    size_t bytes; int32_t nnz;
    OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    const rvsp_kernel_info_t *kernel; const char *reason;
    OK(rvsp_spgemm_get_selected_kernel(d, &kernel, &reason));
    CHECK(kernel->algorithm == RVSP_SPGEMM_ALGO_HASH && strlen(reason));
    OK(rvsp_spgemm_get_stats(d, &stats));
    CHECK(stats.intermediate_products == 8 && stats.output_nnz == 8);
    CHECK(stats.max_output_row_nnz == 8 && stats.max_a_row_nnz == 1);
    CHECK(stats.conventional_flops == 16 && stats.products_per_output == 1);
    CHECK(stats.variance_products == 0 && stats.contiguous_b_fraction == 1);
    CHECK(stats.workspace_bytes == bytes && stats.spa_arithmetic_intensity > 0);
    rvsp_spgemm_descr_destroy(d);
    OK(rvsp_spgemm_descr_create(&d));
    OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_AUTO));
    OK(rvsp_spgemm_set_workspace_limit(d, 16));
    OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    OK(rvsp_spgemm_get_selected_kernel(d, &kernel, &reason));
    CHECK(kernel->algorithm == RVSP_SPGEMM_ALGO_HEAP && bytes == 16);
    rvsp_spgemm_descr_destroy(d);
    rvsp_csr_matrix_t c;
    rvsp_spgemm_options_t opts = {RVSP_BACKEND_AUTO, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
    OK(rvsp_spgemm_csr(&a, &b, &c, &opts));
    CHECK(c.nnz == 8 && ((float *)c.values)[7] == 16);
    rvsp_csr_destroy(&c);
    puts("Explainable AUTO and structural performance model: PASS");
    return 0;
}
