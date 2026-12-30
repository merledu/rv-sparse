/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* Equal product work, different output occupancy: the first row has 512
 * distinct columns, the others combine eight overlapping 64-column rows. */
static void occupancy(rvsp_dtype_t dtype, int threads, int nested)
{
    int32_t ar[9], ac[64], br[65], bc[4096];
    float af[64], bf[4096]; double ad[64], bd[4096];
    for (int r = 0; r <= 8; ++r) ar[r] = r * 8;
    for (int k = 0; k <= 64; ++k) br[k] = k * 64;
    for (int k = 0; k < 64; ++k) {
        ac[k] = k; af[k] = (float)(k % 3 + 1) * 0.5f; ad[k] = af[k];
        for (int p = 0; p < 64; ++p) {
            int at = k * 64 + p;
            bc[at] = 1048000 + (k < 8 ? k * 64 : 0) + p;
            bf[at] = (float)(p % 5 - 2) * 0.5f; bd[at] = bf[at];
        }
    }
    rvsp_csr_matrix_t a = {8, 64, 64, ar, ac, dtype == RVSP_DTYPE_FP64 ? (void *)ad : af,
        dtype, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {64, 1048576, 4096, br, bc,
        dtype == RVSP_DTYPE_FP64 ? (void *)bd : bf, dtype, RVSP_FORMAT_CSR, 0};
    for (size_t k = 0; k < rvsp_spgemm_kernel_count(); ++k) {
        const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(k);
        if ((info->dtype != dtype && info->algorithm != RVSP_SPGEMM_ALGO_AUTO) ||
            !rvsp_spgemm_kernel_available(info->algorithm)) continue;
        rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
        OK(rvsp_spgemm_set_algo(d, info->algorithm));
        OK(rvsp_spgemm_set_threads(d, threads));
        size_t bytes; int32_t nnz;
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
        CHECK(nnz == 960);
        if (info->algorithm == RVSP_SPGEMM_ALGO_HASH ||
            info->algorithm == RVSP_SPGEMM_ALGO_HASH_MIX ||
            info->algorithm == RVSP_SPGEMM_ALGO_HASH_F64) {
            size_t expected = dtype == RVSP_DTYPE_FP64 ? 12288 : 8192;
            if (threads == 4) expected += 3 * (dtype == RVSP_DTYPE_FP64 ? 1536 : 1024);
            CHECK(bytes == expected);
            /* A budget below the old replicated maximum now fits exactly. */
            OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
            rvsp_spgemm_descr_destroy(d); OK(rvsp_spgemm_descr_create(&d));
            OK(rvsp_spgemm_set_algo(d, info->algorithm)); OK(rvsp_spgemm_set_threads(d, threads));
            OK(rvsp_spgemm_set_workspace_limit(d, expected - 1));
            CHECK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz) == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
            OK(rvsp_spgemm_set_workspace_limit(d, expected));
            OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
            CHECK(bytes == expected);
        }
        if (info->algorithm == RVSP_SPGEMM_ALGO_AUTO) {
            size_t expected = dtype == RVSP_DTYPE_FP64 ? 12288 : 8192;
            if (threads == 4) expected += 3 * (dtype == RVSP_DTYPE_FP64 ? 1536 : 1024);
            rvsp_spgemm_descr_destroy(d); OK(rvsp_spgemm_descr_create(&d));
            OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_AUTO));
            OK(rvsp_spgemm_set_threads(d, threads)); OK(rvsp_spgemm_set_workspace_limit(d, expected));
            OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
            const rvsp_kernel_info_t *selected; const char *reason;
            OK(rvsp_spgemm_get_selected_kernel(d, &selected, &reason));
            CHECK(selected->algorithm == (dtype == RVSP_DTYPE_FP64 ?
                RVSP_SPGEMM_ALGO_HASH_F64 : RVSP_SPGEMM_ALGO_HASH));
            CHECK(bytes == expected);
        }
        size_t width = dtype == RVSP_DTYPE_FP64 ? sizeof(double) : sizeof(float);
        rvsp_csr_matrix_t c = {8, b.cols, nnz, malloc(9 * sizeof(int32_t)),
            malloc((size_t)nnz * sizeof(int32_t)), malloc((size_t)nnz * width), dtype, RVSP_FORMAT_CSR, 1};
        unsigned char *ws = malloc(bytes + 32); CHECK(ws && c.row_ptr && c.col_idx && c.values);
        OK(rvsp_spgemm_bind_output(d, &c));
        for (int repeat = 0; repeat < 2; ++repeat) {
            memset(ws, 0xa5, bytes + 32);
            OK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes));
            for (int r = 0; r < 8; ++r) {
                CHECK(c.row_ptr[r + 1] - c.row_ptr[r] == (r ? 64 : 512));
                for (int32_t cp = c.row_ptr[r]; cp < c.row_ptr[r + 1]; ++cp) {
                    CHECK(c.col_idx[cp] == 1048000 + cp - c.row_ptr[r]);
                    double expected = 0;
                    for (int32_t ap = ar[r]; ap < ar[r + 1]; ++ap)
                        for (int32_t bp = br[ac[ap]]; bp < br[ac[ap] + 1]; ++bp)
                            if (bc[bp] == c.col_idx[cp]) expected += ad[ap] * bd[bp];
                    double value = dtype == RVSP_DTYPE_FP64 ? ((double *)c.values)[cp] : ((float *)c.values)[cp];
                    CHECK(value == expected);
                }
            }
            for (size_t p = bytes; p < bytes + 32; ++p) CHECK(ws[p] == 0xa5);
        }
        rvsp_spgemm_stats_t stats; OK(rvsp_spgemm_get_stats(d, &stats));
        CHECK(stats.workspace_bytes == bytes && stats.planned_threads == threads);
        CHECK(stats.last_threads_used >= 1 && stats.last_threads_used <= threads);
        if (nested) CHECK(stats.last_threads_used == 1);
        free(ws); rvsp_csr_destroy(&c); rvsp_spgemm_descr_destroy(d);
    }
}

static void empty_partitions(int threads)
{
    int32_t ar[] = {0, 1, 1, 1, 1, 1, 1, 1, 1}, ac[] = {0}; float av[] = {2};
    int32_t br[] = {0, 256}, bc[256]; float bv[256];
    for (int p = 0; p < 256; ++p) { bc[p] = p; bv[p] = (float)p; }
    rvsp_csr_matrix_t a = {8, 1, 1, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {1, 1048576, 256, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    for (int empty = 0; empty < 2; ++empty) {
        for (size_t k = 0; k < rvsp_spgemm_kernel_count(); ++k) {
            const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(k);
            if (info->dtype != RVSP_DTYPE_FP32 || !rvsp_spgemm_kernel_available(info->algorithm)) continue;
            rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
            OK(rvsp_spgemm_set_algo(d, info->algorithm)); OK(rvsp_spgemm_set_threads(d, threads));
            size_t bytes; int32_t nnz; OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
            CHECK(nnz == (empty ? 0 : 256));
            if (empty) CHECK(bytes == sizeof(float));
            if (!empty && info->algorithm == RVSP_SPGEMM_ALGO_HASH) CHECK(bytes == 4096);
            rvsp_csr_matrix_t c = {8, b.cols, nnz, malloc(9 * sizeof(int32_t)),
                malloc(256 * sizeof(int32_t)), malloc(256 * sizeof(float)), RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
            unsigned char *ws = malloc(bytes + 32); CHECK(ws && c.row_ptr && c.col_idx && c.values);
            memset(ws, 0xa5, bytes + 32);
            OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
            for (int p = 0; p < nnz; ++p) CHECK(c.col_idx[p] == p && ((float *)c.values)[p] == 2 * bv[p]);
            for (size_t p = bytes; p < bytes + 32; ++p) CHECK(ws[p] == 0xa5);
            free(ws); rvsp_csr_destroy(&c); rvsp_spgemm_descr_destroy(d);
        }
        for (int r = 1; r <= 8; ++r) ar[r] = 0;
        a.nnz = 0; /* All partitions now have no structural products. */
    }
}

int main(void)
{
    rvsp_hardware_info_t hw; OK(rvsp_get_hardware_info(&hw));
    int threads = hw.openmp ? 4 : 1;
    occupancy(RVSP_DTYPE_FP32, threads, 0); occupancy(RVSP_DTYPE_FP64, threads, 0);
    empty_partitions(threads);
#ifdef _OPENMP
    omp_set_max_active_levels(1);
#pragma omp parallel num_threads(2)
    {
#pragma omp single
        { occupancy(RVSP_DTYPE_FP32, 4, 1); occupancy(RVSP_DTYPE_FP64, 4, 1); empty_partitions(4); }
    }
#endif
    puts("Partition-local capacities, constrained/nested teams and exact budgets: PASS");
    return 0;
}
