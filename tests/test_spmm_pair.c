/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_ops.h"
#include "test_helpers.h"
#include <string.h>

static void exercise(rvsp_backend_t backend)
{
    int32_t rp[] = {0, 4, 8, 12, 16, 16, 16, 20, 24};
    int32_t ci[] = {0, 3, 97, 502, 0, 3, 97, 502,
        1, 5, 100, 501, 1, 5, 101, 501, 3, 99, 300, 502, 3, 99, 300, 502};
    float av[24];
    for (int i = 0; i < 24; ++i) av[i] = (float)(i % 7 - 3) * .125f;
    rvsp_csr_matrix_t a = {8, 503, 24, rp, ci, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    const int widths[] = {1, 3, 7, 17, 63, 127, 137};
    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
        int32_t nrhs = widths[w]; size_t ldb = (size_t)nrhs + 3, ldc = (size_t)nrhs + 5;
        float *b = malloc((size_t)a.cols * ldb * sizeof(*b));
        float *out = malloc((size_t)a.rows * ldc * sizeof(*out));
        float *ref = malloc((size_t)a.rows * ldc * sizeof(*ref));
        CHECK(b && out && ref);
        for (size_t p = 0; p < (size_t)a.cols * ldb; ++p) b[p] = (float)(p % 23) * .0625f;
        for (int rows = 7; rows <= 8; ++rows) {
            a.rows = rows; a.nnz = rp[rows];
            for (size_t p = 0; p < 8 * ldc; ++p) out[p] = ref[p] = 999;
            OK(rvsp_spmm_csr(&a, b, ldb, nrhs, ref, ldc, RVSP_BACKEND_SCALAR));
            OK(rvsp_spmm_csr_rowpair_f32(&a, b, ldb, nrhs, out, ldc, backend));
            for (int r = 0; r < rows; ++r) {
                for (int j = 0; j < nrhs; ++j) CHECK(near_f32(out[(size_t)r * ldc + j], ref[(size_t)r * ldc + j]));
                for (size_t j = (size_t)nrhs; j < ldc; ++j) CHECK(out[(size_t)r * ldc + j] == 999);
            }
            if (rows == 7) for (size_t j = 0; j < ldc; ++j) CHECK(out[7 * ldc + j] == 999);
        }
        a.rows = 8; a.nnz = 24;
        free(b); free(out); free(ref);
    }
    float x[8] = {0}, y[8] = {0};
    OK(rvsp_spmm_csr_rowpair_f32(&a, NULL, 0, 0, NULL, 0, backend));
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 1, -1, y, 1, backend) == RVSP_ERROR_INVALID_ARGUMENT);
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 0, 1, y, 1, backend) == RVSP_ERROR_INVALID_ARGUMENT);
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, SIZE_MAX, 2, y, 2, backend) == RVSP_ERROR_INDEX_OVERFLOW);
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, NULL, 2, 2, y, 2, backend) == RVSP_ERROR_NULL_POINTER);
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 2, 2, NULL, 2, backend) == RVSP_ERROR_NULL_POINTER);
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 2, 2, x, 2, backend) == RVSP_ERROR_INVALID_ARGUMENT);
    ci[1] = ci[0];
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 2, 2, y, 2, backend) == RVSP_ERROR_INVALID_CSR);
    ci[1] = 3;
    a.dtype = RVSP_DTYPE_FP64;
    CHECK(rvsp_spmm_csr_rowpair_f32(&a, x, 2, 2, y, 2, backend) == RVSP_ERROR_UNSUPPORTED_DTYPE);
    {
        int32_t empty_rp[] = {0, 0, 0, 0};
        rvsp_csr_matrix_t empty = {3, 0, 0, empty_rp, NULL, NULL, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        float out[] = {99, 99, 99, 99, 99, 99, 99, 99, 99};
        OK(rvsp_spmm_csr_rowpair_f32(&empty, NULL, 2, 2, out, 3, backend));
        for (int i = 0; i < 3; ++i) CHECK(out[3 * i] == 0 && out[3 * i + 1] == 0 && out[3 * i + 2] == 99);
        empty.rows = 0;
        OK(rvsp_spmm_csr_rowpair_f32(&empty, NULL, 3, 3, NULL, 3, backend));
    }
    {
        int32_t erp[] = {0, 1, 2}, eci[] = {0, 0};
        float val[] = {0, 2}, dense[] = {NAN}, out[2];
        rvsp_csr_matrix_t e = {2, 1, 2, erp, eci, val, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        OK(rvsp_spmm_csr_rowpair_f32(&e, dense, 1, 1, out, 1, backend));
        CHECK(isnan(out[0]) && isnan(out[1]));
    }
}
int main(void)
{
    CHECK((int)RVSP_SPMM_ALGO_ROWPAIR_F32 == 1);
    CHECK(rvsp_spmm_kernel_count() >= 1);
    const rvsp_spmm_kernel_info_t *info = rvsp_spmm_kernel_info(0);
    CHECK(info && !strcmp(info->name, "rvv_spmm_rowpair_f32"));
    CHECK(!strcmp(info->executor, "rvsp_spmm_rowpair_rvv_f32"));
    CHECK(!rvsp_spmm_kernel_info(rvsp_spmm_kernel_count()));
    CHECK(!rvsp_spmm_kernel_available((rvsp_spmm_algo_t)999));
    CHECK(rvsp_spmm_kernel_available(RVSP_SPMM_ALGO_ROWPAIR_F32) == rvsp_rvv_available());
    CHECK(rvsp_spmm_csr_rowpair_f32(NULL, NULL, 0, 0, NULL, 0, RVSP_BACKEND_SCALAR) == RVSP_ERROR_NULL_POINTER);
    exercise(RVSP_BACKEND_SCALAR); exercise(RVSP_BACKEND_AUTO);
    if (rvsp_rvv_available()) exercise(RVSP_BACKEND_RVV_INTRINSICS);
    else {
        int32_t rp[] = {0};
        rvsp_csr_matrix_t a = {0, 0, 0, rp, NULL, NULL, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        CHECK(rvsp_spmm_csr_rowpair_f32(&a, NULL, 0, 0, NULL, 0, RVSP_BACKEND_RVV_INTRINSICS) == RVSP_ERROR_UNSUPPORTED_BACKEND);
        CHECK(rvsp_spmm_csr_rowpair_f32(&a, NULL, 0, 0, NULL, 0, RVSP_BACKEND_HASH) == RVSP_ERROR_UNSUPPORTED_BACKEND);
    }
    puts("Paired-pattern FP32 SpMM: matched/unrelated/empty rows, tails, strides and dispatch: PASS");
    return 0;
}
