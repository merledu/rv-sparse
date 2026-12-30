/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_ops.h"
#include "test_helpers.h"
int main(void)
{
    int32_t ri[] = {0, 0, 2, 3}, ci[] = {0, 4, 2, 1}; float v[] = {2, -1, 3, 0};
    rvsp_csr_matrix_t a; OK(rvsp_coo_to_csr(4, 5, 4, ri, ci, v, RVSP_DTYPE_FP32, &a));
    float x[] = {1, 2, 3, 4, 5}, y[4];
    OK(rvsp_spmv_csr(&a, x, y, RVSP_BACKEND_SCALAR));
    CHECK(y[0] == -3 && y[1] == 0 && y[2] == 9 && y[3] == 0);
    OK(rvsp_spmv_csr(&a, x, y, RVSP_BACKEND_AUTO)); CHECK(y[0] == -3 && y[2] == 9);
    if (!rvsp_rvv_available()) CHECK(rvsp_spmv_csr(&a, x, y, RVSP_BACKEND_RVV_INTRINSICS) == RVSP_ERROR_UNSUPPORTED_BACKEND);
    rvsp_bsr_matrix_t bsr; rvsp_sell_matrix_t sell;
    OK(rvsp_csr_to_bsr(&a, 3, 2, &bsr)); OK(rvsp_spmv_bsr_f32(&bsr, x, y)); CHECK(y[0] == -3 && y[2] == 9);
    OK(rvsp_csr_to_sell(&a, 2, 4, &sell)); OK(rvsp_spmv_sell_f32(&sell, x, y)); CHECK(y[0] == -3 && y[2] == 9);
    rvsp_bsr_destroy(&bsr); rvsp_sell_destroy(&sell);
    {
        int32_t erp[] = {0, 0, 0}; float empty_y[] = {99, 99, 99};
        rvsp_csr_matrix_t empty = {2, 5, 0, erp, NULL, NULL, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        OK(rvsp_csr_to_bsr(&empty, 2, 2, &bsr));
        OK(rvsp_spmv_bsr_f32(&bsr, NULL, empty_y));
        CHECK(empty_y[0] == 0 && empty_y[1] == 0 && empty_y[2] == 99);
        rvsp_bsr_destroy(&bsr); empty_y[0] = empty_y[1] = 99;
        OK(rvsp_csr_to_sell(&empty, 2, 4, &sell));
        OK(rvsp_spmv_sell_f32(&sell, NULL, empty_y));
        CHECK(empty_y[0] == 0 && empty_y[1] == 0 && empty_y[2] == 99);
        rvsp_sell_destroy(&sell);
    }
    for (int nrhs = 1; nrhs <= 137; nrhs = nrhs == 1 ? 9 : 137 + (nrhs == 137)) {
        size_t ldb = (size_t)nrhs + 2, ldc = (size_t)nrhs + 3;
        float *b = malloc(5 * ldb * sizeof(float)), *c = malloc(4 * ldc * sizeof(float)); CHECK(b && c);
        for (size_t p = 0; p < 5 * ldb; ++p) b[p] = (float)(p % 7) * 0.25f;
        for (size_t p = 0; p < 4 * ldc; ++p) c[p] = 99;
        OK(rvsp_spmm_csr(&a, b, ldb, nrhs, c, ldc, RVSP_BACKEND_AUTO));
        for (int r = 0; r < 4; ++r) for (int j = 0; j < nrhs; ++j) {
            float ref = 0;
            for (int p = a.row_ptr[r]; p < a.row_ptr[r + 1]; ++p)
                ref += ((float *)a.values)[p] * b[(size_t)a.col_idx[p] * ldb + j];
            CHECK(near_f32(c[(size_t)r * ldc + j], ref));
        }
        for (int r = 0; r < 4; ++r) CHECK(c[(size_t)r * ldc + nrhs] == 99);
        free(b); free(c);
    }
    OK(rvsp_spmm_csr(&a, NULL, 0, 0, NULL, 0, RVSP_BACKEND_SCALAR));
    CHECK(rvsp_spmm_csr(&a, x, SIZE_MAX, 2, y, 2, RVSP_BACKEND_SCALAR) == RVSP_ERROR_INDEX_OVERFLOW);
    CHECK(rvsp_spmv_csr(&a, x, x, RVSP_BACKEND_SCALAR) == RVSP_ERROR_INVALID_ARGUMENT);
    rvsp_csr_destroy(&a);
    double dv[] = {2, -1, 3, 0}, dx[] = {1, 2, 3, 4, 5}, dy[4];
    OK(rvsp_coo_to_csr(4, 5, 4, ri, ci, dv, RVSP_DTYPE_FP64, &a));
    OK(rvsp_spmv_csr(&a, dx, dy, RVSP_BACKEND_SCALAR)); CHECK(dy[0] == -3 && dy[2] == 9);
    OK(rvsp_spmv_csr(&a, dx, dy, RVSP_BACKEND_AUTO)); CHECK(dy[0] == -3 && dy[2] == 9);
    OK(rvsp_spmm_csr(&a, dx, 1, 1, dy, 1, RVSP_BACKEND_AUTO)); CHECK(dy[0] == -3 && dy[2] == 9);
    rvsp_csr_destroy(&a);
    /* A long irregular dot product exercises reductions and VL tails. */
    int32_t rp[] = {0, 1, 138, 138}, idx[138];
    float fval[138], fx[137], fy[3], reference[3];
    double dval[138], lx[137], ly[3];
    idx[0] = 136; fval[0] = 1; dval[0] = 1;
    for (int i = 0; i < 137; ++i) {
        idx[i + 1] = i; fval[i + 1] = (float)(i % 5 - 2) * 0.125f;
        dval[i + 1] = fval[i + 1]; fx[i] = (float)(i % 7) * 0.25f; lx[i] = fx[i];
    }
    a = (rvsp_csr_matrix_t){3, 137, 138, rp, idx, fval, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    OK(rvsp_spmv_csr(&a, fx, reference, RVSP_BACKEND_SCALAR));
    OK(rvsp_spmv_csr(&a, fx, fy, RVSP_BACKEND_AUTO));
    for (int r = 0; r < 3; ++r) CHECK(near_f32(fy[r], reference[r]));
    a.dtype = RVSP_DTYPE_FP64; a.values = dval;
    OK(rvsp_spmv_csr(&a, lx, ly, RVSP_BACKEND_AUTO));
    for (int r = 0; r < 3; ++r) CHECK(fabs(ly[r] - reference[r]) < 1e-12);
    puts("CSR/BSR/SELL SpMV and tiled FP32/FP64 SpMM: PASS"); return 0;
}
