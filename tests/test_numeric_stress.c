/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <float.h>
#include "rv_sparse_ops.h"
#include "test_helpers.h"
enum { M = 4, K = 97, N = 33, RHS = 19, LDC = 21 };
static uint32_t state = 42;
static float value(void)
{
    static const float scales[] = {1e-4f, 1e-2f, .5f, 1, 2, 1e2f, 1e4f};
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return ((int)(state % 2001) - 1000) * .001f * scales[(state >> 12) % 7];
}
static void bounded(long double got, long double expected, long double sum_abs, int count, long double eps)
{
    /* Forward error scales with accumulated magnitudes, not a nearly
     * cancelled result. Products stay inside FP32's finite range. */
    CHECK(isfinite(got));
    CHECK(fabsl(got - expected) <= 8 * eps * (count + 1) * sum_abs + 1e-12L);
}
int main(void)
{
    int32_t ar[M + 1], ac[M * K], br[K + 1], bc[K * N];
    float av[M * K], bv[K * N], x[K], ym[M], dense[M * LDC];
    double ad[M * K], bd[K * N], xd[K], yd[M], ddense[M * LDC];
    int32_t at = 0; ar[0] = 0;
    for (int r = 0; r < M; ++r) {
        if (r != 1) for (int k = 0; k < K; ++k) { ac[at] = k; av[at] = value(); ad[at] = av[at]; ++at; }
        ar[r + 1] = at;
    }
    for (int k = 0; k < K; ++k) {
        br[k] = k * N; x[k] = value(); xd[k] = x[k];
        for (int c = 0; c < N; ++c) { int p = k * N + c; bc[p] = c; bv[p] = value(); bd[p] = bv[p]; }
    }
    br[K] = K * N;
    rvsp_csr_matrix_t a = {M, K, at, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {K, N, K * N, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    long double reference[M * N] = {0}, magnitude[M * N] = {0};
    for (int r = 0; r < M; ++r) for (int p = ar[r]; p < ar[r + 1]; ++p)
        for (int c = 0; c < N; ++c) {
            long double product = (long double)av[p] * bv[ac[p] * N + c];
            reference[r * N + c] += product; magnitude[r * N + c] += fabsl(product);
        }
    rvsp_hardware_info_t hw; OK(rvsp_get_hardware_info(&hw));
    for (size_t i = 0; i < rvsp_spgemm_kernel_count(); ++i) {
        const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(i);
        if (info->dtype != RVSP_DTYPE_FP32 || !rvsp_spgemm_kernel_available(info->algorithm)) continue;
        rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
        OK(rvsp_spgemm_set_algo(d, info->algorithm));
        if (hw.openmp) OK(rvsp_spgemm_set_threads(d, 3));
        size_t bytes; int32_t nnz;
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz)); CHECK(nnz == 3 * N);
        int32_t cr[M + 1], cc[M * N]; float cv[M * N];
        rvsp_csr_matrix_t c = {M, N, nnz, cr, cc, cv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        void *ws = malloc(bytes); CHECK(ws);
        OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
        OK(rvsp_csr_validate_canonical(&c));
        CHECK(cr[1] == N && cr[2] == N && cr[3] == 2 * N && cr[4] == 3 * N);
        for (int r = 0; r < M; ++r) for (int p = cr[r]; p < cr[r + 1]; ++p) {
            int index = r * N + cc[p];
            bounded(cv[p], reference[index], magnitude[index], ar[r + 1] - ar[r], FLT_EPSILON);
        }
        free(ws); rvsp_spgemm_descr_destroy(d);
    }
    OK(rvsp_spmv_csr(&a, x, ym, RVSP_BACKEND_AUTO));
    for (int r = 0; r < M; ++r) {
        long double expected = 0, sum_abs = 0;
        for (int p = ar[r]; p < ar[r + 1]; ++p) { long double product = (long double)av[p] * x[ac[p]];
            expected += product; sum_abs += fabsl(product); }
        bounded(ym[r], expected, sum_abs, ar[r + 1] - ar[r], FLT_EPSILON);
    }
    for (int p = 0; p < M * LDC; ++p) dense[p] = 99;
    OK(rvsp_spmm_csr(&a, bv, N, RHS, dense, LDC, RVSP_BACKEND_AUTO));
    for (int r = 0; r < M; ++r) for (int c = 0; c < RHS; ++c)
        bounded(dense[r * LDC + c], reference[r * N + c], magnitude[r * N + c], ar[r + 1] - ar[r], FLT_EPSILON);
    for (int r = 0; r < M; ++r) CHECK(dense[r * LDC + RHS] == 99);
    a.values = ad; b.values = bd; a.dtype = b.dtype = RVSP_DTYPE_FP64;
    rvsp_spgemm_options_t options = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP64, RVSP_DTYPE_FP64};
    rvsp_csr_matrix_t dc; OK(rvsp_spgemm_csr(&a, &b, &dc, &options));
    for (int r = 0; r < M; ++r) for (int p = dc.row_ptr[r]; p < dc.row_ptr[r + 1]; ++p) {
        int index = r * N + dc.col_idx[p];
        bounded(((double *)dc.values)[p], reference[index], magnitude[index], ar[r + 1] - ar[r], DBL_EPSILON);
    }
    rvsp_csr_destroy(&dc);
    OK(rvsp_spmv_csr(&a, xd, yd, RVSP_BACKEND_AUTO));
    for (int r = 0; r < M; ++r) {
        long double expected = 0, sum_abs = 0;
        for (int p = ar[r]; p < ar[r + 1]; ++p) { long double product = (long double)ad[p] * xd[ac[p]];
            expected += product; sum_abs += fabsl(product); }
        bounded(yd[r], expected, sum_abs, ar[r + 1] - ar[r], DBL_EPSILON);
    }
    OK(rvsp_spmm_csr(&a, bd, N, RHS, ddense, LDC, RVSP_BACKEND_AUTO));
    for (int r = 0; r < M; ++r) for (int c = 0; c < RHS; ++c)
        bounded(ddense[r * LDC + c], reference[r * N + c], magnitude[r * N + c], ar[r + 1] - ar[r], DBL_EPSILON);
    puts("FP32/FP64 dynamic range, cancellation, FMA and reduction error bounds: PASS"); return 0;
}
