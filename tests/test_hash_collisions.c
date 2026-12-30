/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ar[] = {0, 4, 5}, ac[] = {0, 1, 2, 3, 2}; float av[] = {1, -1, 2, 3, -2};
    int32_t br[] = {0, 4, 8, 12, 16}, bc[16]; float bv[16];
    const int32_t columns[] = {0, 1024, 4096, 65536};
    for (int p = 0; p < 16; ++p) { bc[p] = columns[p % 4]; bv[p] = (float)(p % 7 - 3); }
    rvsp_csr_matrix_t a = {2, 4, 5, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {4, 65537, 16, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t reference; OK(rvsp_spgemm_csr(&a, &b, &reference, NULL));
    const rvsp_spgemm_algo_t algorithms[] = {RVSP_SPGEMM_ALGO_HASH, RVSP_SPGEMM_ALGO_HASH_MIX};
    for (size_t i = 0; i < sizeof(algorithms) / sizeof(algorithms[0]); ++i) {
        rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
        OK(rvsp_spgemm_set_algo(d, algorithms[i]));
        size_t bytes; int32_t nnz;
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz)); CHECK(bytes <= 128 && nnz == reference.nnz);
        int32_t cr[3], cc[8]; float cv[8];
        rvsp_csr_matrix_t c = {2, 65537, nnz, cr, cc, cv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        void *ws = malloc(bytes); CHECK(ws); memset(ws, 0xa5, bytes);
        for (int repeat = 0; repeat < 2; ++repeat) {
            OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
            CHECK(!memcmp(cr, reference.row_ptr, sizeof(cr)));
            CHECK(!memcmp(cc, reference.col_idx, (size_t)nnz * sizeof(int32_t)));
            for (int p = 0; p < nnz; ++p) CHECK(near_f32(cv[p], ((float *)reference.values)[p]));
        }
        free(ws); rvsp_spgemm_descr_destroy(d);
    }
    rvsp_csr_destroy(&reference); puts("Structured hash collisions, clearing and wide columns: PASS"); return 0;
}
