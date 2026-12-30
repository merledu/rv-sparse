/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ari[40], aci[40], bri[80], bci[80]; float av[40], bv[80];
    int na = 0;
    for (int r = 0; r < 19; ++r) for (int k = 0; k < (r == 0 ? 8 : 1); ++k) {
        ari[na] = r; aci[na] = (k + r) % 8; av[na++] = (float)(r + 1);
    }
    for (int p = 0; p < 80; ++p) { bri[p] = p % 8; bci[p] = (p * 3) % 37; bv[p] = (float)(p % 5) * 0.5f; }
    rvsp_csr_matrix_t a, b, reference;
    OK(rvsp_coo_to_csr(19, 8, na, ari, aci, av, RVSP_DTYPE_FP32, &a));
    OK(rvsp_coo_to_csr(8, 37, 80, bri, bci, bv, RVSP_DTYPE_FP32, &b));
    OK(rvsp_spgemm_csr(&a, &b, &reference, NULL));
    rvsp_hardware_info_t hw; OK(rvsp_get_hardware_info(&hw));
    for (size_t i = 0; i < rvsp_spgemm_kernel_count(); ++i) {
        const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(i);
        if (info->dtype != RVSP_DTYPE_FP32 || !rvsp_spgemm_kernel_available(info->algorithm)) continue;
        rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
        OK(rvsp_spgemm_set_algo(d, info->algorithm));
        CHECK(rvsp_spgemm_set_threads(d, 0) == RVSP_ERROR_INVALID_ARGUMENT);
        if (hw.openmp) OK(rvsp_spgemm_set_threads(d, 4));
        else CHECK(rvsp_spgemm_set_threads(d, 4) == RVSP_ERROR_UNSUPPORTED_BACKEND);
        size_t bytes; int32_t nnz;
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
        rvsp_csr_matrix_t c = {19, 37, nnz, malloc(20 * sizeof(int32_t)),
            malloc(((size_t)nnz + 1) * sizeof(int32_t)), malloc(((size_t)nnz + 1) * sizeof(float)),
            RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
        void *ws = malloc(bytes); CHECK(ws && c.row_ptr && c.col_idx && c.values);
        for (int repeat = 0; repeat < 3; ++repeat) {
            OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
            CHECK(c.nnz == reference.nnz && !memcmp(c.row_ptr, reference.row_ptr, 20 * sizeof(int32_t)));
            CHECK(!memcmp(c.col_idx, reference.col_idx, (size_t)nnz * sizeof(int32_t)));
            for (int p = 0; p < nnz; ++p) CHECK(near_f32(((float *)c.values)[p], ((float *)reference.values)[p]));
        }
        rvsp_spgemm_stats_t stats; OK(rvsp_spgemm_get_stats(d, &stats));
        CHECK(stats.planned_threads == (hw.openmp ? 4 : 1));
        CHECK(stats.last_threads_used >= 1 && stats.last_threads_used <= stats.planned_threads);
        free(ws); rvsp_csr_destroy(&c); rvsp_spgemm_descr_destroy(d);
    }
    rvsp_csr_destroy(&a); rvsp_csr_destroy(&b); rvsp_csr_destroy(&reference);
    puts("Work-based row partitions and private scratch: PASS");
    return 0;
}
