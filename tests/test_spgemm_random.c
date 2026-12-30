/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include <limits.h>
#include "rv_sparse.h"
#include "test_helpers.h"

static uint32_t state = 42;
static uint32_t random_u32(void)
{
    state = state * UINT32_C(1664525) + UINT32_C(1013904223);
    return state;
}
static void random_matrix(rvsp_csr_matrix_t *a, int32_t rows, int32_t cols)
{
    size_t cap = (size_t)rows * (size_t)cols + 1;
    *a = (rvsp_csr_matrix_t){rows, cols, 0, calloc((size_t)rows + 1, sizeof(int32_t)),
        malloc(cap * sizeof(int32_t)), malloc(cap * sizeof(float)),
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    CHECK(a->row_ptr && a->col_idx && a->values);
    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t c = 0; c < cols; ++c) {
            if (random_u32() % 5 < 2) {
                a->col_idx[a->nnz] = c;
                ((float *)a->values)[a->nnz++] = ((int)(random_u32() % 9) - 4) * 0.25f;
            }
        }
        a->row_ptr[r + 1] = a->nnz;
    }
}
static void run(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
                rvsp_spgemm_algo_t algo)
{
    rvsp_spgemm_descr_t d;
    OK(rvsp_spgemm_descr_create(&d));
    OK(rvsp_spgemm_set_algo(d, algo));
    size_t bytes; int32_t nnz;
    OK(rvsp_spgemm_work_estimation(d, a, b, &bytes, &nnz));
    size_t size = (size_t)a->rows * b->cols + 1;
    float *ref = calloc(size, sizeof(float));
    unsigned char *seen = calloc(size, 1);
    CHECK(ref && seen);
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t ap = a->row_ptr[r]; ap < a->row_ptr[r + 1]; ++ap) {
            int32_t k = a->col_idx[ap];
            for (int32_t bp = b->row_ptr[k]; bp < b->row_ptr[k + 1]; ++bp) {
                size_t p = (size_t)r * b->cols + b->col_idx[bp];
                ref[p] += ((float *)a->values)[ap] * ((float *)b->values)[bp];
                seen[p] = 1;
            }
        }
    size_t alloc = (size_t)nnz + 1;
    rvsp_csr_matrix_t c = {a->rows, b->cols, nnz,
        malloc(((size_t)a->rows + 1) * sizeof(int32_t)),
        malloc(alloc * sizeof(int32_t)), malloc(alloc * sizeof(float)),
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    void *ws = malloc(bytes);
    CHECK(ws && c.row_ptr && c.col_idx && c.values);
    memset(ws, 0xa5, bytes); /* Workspace must not require caller initialization. */
    for (int repeat = 0; repeat < 2; ++repeat) {
        OK(rvsp_spgemm_compute(d, a, b, &c, ws));
        OK(rvsp_csr_validate_canonical(&c));
        int32_t p = 0;
        for (int32_t r = 0; r < a->rows; ++r) {
            CHECK(c.row_ptr[r] == p);
            for (int32_t col = 0; col < b->cols; ++col)
                if (seen[(size_t)r * b->cols + col]) {
                    CHECK(p < c.nnz && c.col_idx[p] == col);
                    CHECK(near_f32(((float *)c.values)[p], ref[(size_t)r * b->cols + col]));
                    ++p;
                }
        }
        CHECK(p == c.nnz);
        /* Recycled output memory at the same address must be repopulated. */
        memset(c.col_idx, 0xa5, alloc * sizeof(int32_t));
        rvsp_spgemm_invalidate_structure(d);
    }
    rvsp_csr_destroy(&c); free(ws); free(ref); free(seen);
    rvsp_spgemm_descr_destroy(d);
}
int main(void)
{
    for (int trial = 0; trial < 80; ++trial) {
        int32_t m = (int32_t)(random_u32() % 12), k = (int32_t)(random_u32() % 15);
        int32_t n = trial % 3 ? (int32_t)(random_u32() % 23) : 137;
        rvsp_csr_matrix_t a, b;
        random_matrix(&a, m, k); random_matrix(&b, k, n);
        for (size_t s = 0; s < rvsp_spgemm_kernel_count(); ++s) {
            rvsp_spgemm_algo_t algo = rvsp_spgemm_kernel_info(s)->algorithm;
            if (rvsp_spgemm_kernel_info(s)->dtype == RVSP_DTYPE_FP32 &&
                rvsp_spgemm_kernel_available(algo)) run(&a, &b, algo);
        }
        rvsp_csr_destroy(&a); rvsp_csr_destroy(&b);
    }
    /* Extremely wide sparse product: a dense workspace would require GiB. */
    int32_t ar[] = {0, 1}, ac[] = {0}, br[] = {0, 3};
    int32_t bc[] = {0, 16, INT32_MAX - 1}, cr[2], cc[3];
    float av[] = {2}, bv[] = {1, 3, -2}, cv[3];
    rvsp_csr_matrix_t a = {1, 1, 1, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {1, INT32_MAX, 3, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t c = {1, INT32_MAX, 3, cr, cc, cv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_spgemm_descr_t d;
    OK(rvsp_spgemm_descr_create(&d)); OK(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_HASH));
    size_t bytes; int32_t nnz;
    OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    CHECK(bytes <= 128 && nnz == 3);
    void *ws = malloc(bytes); CHECK(ws);
    OK(rvsp_spgemm_compute(d, &a, &b, &c, ws));
    CHECK(cc[2] == INT32_MAX - 1 && cv[0] == 2 && cv[1] == 6 && cv[2] == -4);
    free(ws); rvsp_spgemm_descr_destroy(d);
    puts("Randomized dense reference and hypersparse hash: PASS");
    return 0;
}
