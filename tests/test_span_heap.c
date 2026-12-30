/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
static void run(int32_t *columns, int32_t count, size_t expected_bytes, int threads)
{
    int32_t ar[] = {0, 2, 2, 4}, ac[] = {0, 1, 0, 1}, br[] = {0, count, 2 * count};
    float av[] = {2, -2, 0, 3}, *bv = malloc((size_t)2 * count * sizeof(float));
    CHECK(bv);
    for (int32_t p = 0; p < 2 * count; ++p) bv[p] = (float)(p % 7 - 3) * .25f;
    rvsp_csr_matrix_t a = {3, 2, 4, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    if (columns[0] == 0) {
        /* First row is compact, last row needs heap, sharing one workspace. */
        ar[1] = ar[2] = 1; ar[3] = 3; ac[0] = 1; ac[1] = 0; ac[2] = 1; a.nnz = 3;
        bv[0] = NAN; bv[count] = INFINITY;
    }
    rvsp_csr_matrix_t b = {2, INT32_MAX, 2 * count, br, columns, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_spgemm_descr_t d; size_t bytes; int32_t nnz;
    OK(rvsp_spgemm_descr_create(&d)); OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_SPAN_HEAP));
    OK(rvsp_spgemm_set_threads(d, threads));
    OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    if (threads == 1) CHECK(bytes == expected_bytes);
    unsigned char *ws = malloc(bytes + 16); CHECK(ws); memset(ws, 0xa5, bytes + 16);
    rvsp_csr_matrix_t c = {3, INT32_MAX, nnz, malloc(4 * sizeof(int32_t)),
        malloc((size_t)(nnz + 1) * sizeof(int32_t)), malloc((size_t)(nnz + 1) * sizeof(float)), RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    CHECK(c.row_ptr && c.col_idx && c.values);
    for (int repeat = 0; repeat < 2; ++repeat) {
        rvsp_csr_matrix_t ref = {0};
        rvsp_spgemm_options_t opts = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
        OK(rvsp_spgemm_csr(&a, &b, &ref, &opts));
        if (!repeat) OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
        else OK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes));
        CHECK(c.nnz == ref.nnz && !memcmp(c.row_ptr, ref.row_ptr, 4 * sizeof(int32_t)));
        CHECK(!memcmp(c.col_idx, ref.col_idx, (size_t)c.nnz * sizeof(int32_t)));
        for (int p = 0; p < c.nnz; ++p) {
            float actual = ((float *)c.values)[p], expected = ((float *)ref.values)[p];
            if (isnan(expected)) CHECK(isnan(actual));
            else if (isinf(expected)) CHECK(actual == expected);
            else CHECK(near_f32(actual, expected));
        }
        for (size_t p = bytes; p < bytes + 16; ++p) CHECK(ws[p] == 0xa5);
        rvsp_csr_destroy(&ref); OK(rvsp_spgemm_bind_output(d, &c));
        av[0] *= -2; memset(ws, 0x5a, bytes);
    }
    CHECK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes - 1) == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
    free(ws); free(bv); rvsp_csr_destroy(&c); rvsp_spgemm_descr_destroy(d);
}
int main(void)
{
    CHECK((int)RVSP_SPGEMM_ALGO_SPAN_HEAP == 16);
    int32_t compact[] = {4093, 4096, 4156, 4093, 4096, 4156};
    int32_t edge4096[] = {INT32_MAX - 4096, INT32_MAX - 1, INT32_MAX - 4096, INT32_MAX - 1};
    int32_t edge4097[] = {INT32_MAX - 4097, INT32_MAX - 1, INT32_MAX - 4097, INT32_MAX - 1};
    run(compact, 3, 64 * sizeof(float), 1);
    run(edge4096, 2, 4096 * sizeof(float), 1);
    run(edge4097, 2, 2 * 16, 1);
    int32_t mixed[] = {0, 1, 4096, 4096, 4097, 4098};
    run(mixed, 3, 2 * 16, 1);
    rvsp_hardware_info_t hw; OK(rvsp_get_hardware_info(&hw));
    if (hw.openmp) run(compact, 3, 0, 3);
    puts("Row-relative compact SPA/heap: span boundaries, high indices, binding and scratch: PASS");
    return 0;
}
