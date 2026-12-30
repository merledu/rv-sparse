/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <math.h>
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"

static void compare(const rvsp_csr_matrix_t *got, const rvsp_csr_matrix_t *expected)
{
    CHECK(got->nnz == expected->nnz);
    CHECK(!memcmp(got->row_ptr, expected->row_ptr, ((size_t)got->rows + 1) * sizeof(int32_t)));
    if (got->nnz) CHECK(!memcmp(got->col_idx, expected->col_idx, (size_t)got->nnz * sizeof(int32_t)));
    for (int32_t p = 0; p < got->nnz; ++p) {
        float a = ((const float *)got->values)[p], b = ((const float *)expected->values)[p];
        if (isnan(b)) CHECK(isnan(a));
        else if (isinf(b)) CHECK(a == b);
        else CHECK(isfinite(a) && fabsf(a - b) <= 1e-5f * (1 + fabsf(b)));
    }
}

static rvsp_csr_matrix_t reference(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b)
{
    rvsp_csr_matrix_t result = {0};
    rvsp_spgemm_options_t options = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
    OK(rvsp_spgemm_csr(a, b, &result, &options));
    return result;
}

static void exercise(rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b, int threads)
{
    const rvsp_spgemm_algo_t algorithms[] = {RVSP_SPGEMM_ALGO_WINDOW, RVSP_SPGEMM_ALGO_WINDOW_RVV,
                                            RVSP_SPGEMM_ALGO_WINDOW_ASM};
    for (size_t algorithm = 0; algorithm < sizeof(algorithms) / sizeof(algorithms[0]); ++algorithm) {
        rvsp_spgemm_descr_t plan;
        OK(rvsp_spgemm_descr_create(&plan));
        if (!rvsp_spgemm_kernel_available(algorithms[algorithm])) {
            CHECK(rvsp_spgemm_set_algo(plan, algorithms[algorithm]) == RVSP_ERROR_UNSUPPORTED_BACKEND);
            rvsp_spgemm_descr_destroy(plan);
            continue;
        }
        OK(rvsp_spgemm_set_algo(plan, algorithms[algorithm]));
        OK(rvsp_spgemm_set_threads(plan, threads));
        OK(rvsp_spgemm_set_workspace_limit(plan, 0));
        size_t bytes = 0; int32_t nnz = 0;
        CHECK(rvsp_spgemm_work_estimation(plan, a, b, &bytes, &nnz) == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
        OK(rvsp_spgemm_set_workspace_limit(plan, SIZE_MAX));
        OK(rvsp_spgemm_work_estimation(plan, a, b, &bytes, &nnz));
        CHECK(bytes > 0);
        if (threads == 1) {
            int32_t fan = 0;
            for (int32_t r = 0; r < a->rows; ++r)
                if (a->row_ptr[r + 1] - a->row_ptr[r] > fan) fan = a->row_ptr[r + 1] - a->row_ptr[r];
            CHECK(bytes <= 4 * ((size_t)(b->cols < 4096 ? b->cols : 4096) + fan + 1));
        }
        rvsp_csr_matrix_t got = {a->rows, b->cols, nnz,
            malloc(((size_t)a->rows + 1) * sizeof(int32_t)),
            malloc((size_t)(nnz ? nnz : 1) * sizeof(int32_t)),
            malloc((size_t)(nnz ? nnz : 1) * sizeof(float)),
            RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
        unsigned char *scratch = malloc(bytes + 32);
        CHECK(got.row_ptr && got.col_idx && got.values && scratch);
        memset(scratch, 0xa5, bytes + 32);
        got.row_ptr[0] = -99;
        CHECK(rvsp_spgemm_compute_checked(plan, a, b, &got, scratch, bytes - 1) == RVSP_ERROR_INSUFFICIENT_WORKSPACE);
        CHECK(got.row_ptr[0] == -99);
        CHECK(rvsp_spgemm_compute_checked(plan, a, b, &got, scratch + 1, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        rvsp_csr_matrix_t expected = reference(a, b);
        OK(rvsp_spgemm_compute_checked(plan, a, b, &got, scratch, bytes));
        compare(&got, &expected);
        for (size_t p = bytes; p < bytes + 32; ++p) CHECK(scratch[p] == 0xa5);
        OK(rvsp_spgemm_bind_output(plan, &got));
        for (int32_t p = 0; p < a->nnz; ++p) ((float *)a->values)[p] *= -2;
        rvsp_csr_destroy(&expected); expected = reference(a, b);
        memset(scratch, 0x5a, bytes);
        OK(rvsp_spgemm_compute_values_checked(plan, a, b, &got, scratch, bytes));
        compare(&got, &expected);
        for (size_t p = bytes; p < bytes + 32; ++p) CHECK(scratch[p] == 0xa5);
        rvsp_spgemm_invalidate_structure(plan);
        CHECK(rvsp_spgemm_compute_values_checked(plan, a, b, &got, scratch, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        OK(rvsp_spgemm_compute_checked(plan, a, b, &got, scratch, bytes));
        compare(&got, &expected);
        free(scratch); rvsp_csr_destroy(&got); rvsp_csr_destroy(&expected);
        rvsp_spgemm_descr_destroy(plan);
    }
}

int main(void)
{
    CHECK((int)RVSP_SPGEMM_ALGO_WINDOW == 13);
    CHECK((int)RVSP_SPGEMM_ALGO_WINDOW_RVV == 14);
    CHECK((int)RVSP_SPGEMM_ALGO_WINDOW_ASM == 15);
    rvsp_hardware_info_t hardware;
    OK(rvsp_get_hardware_info(&hardware));
    {
        int32_t ar[] = {0, 2, 2, 5, 7, 8}, ac[] = {0, 1, 1, 2, 3, 0, 2, 3};
        float av[] = {2, -2, 1, 3, -1, 0, 1, 4};
        int32_t br[] = {0, 8, 16, 16, 23};
        int32_t bc[] = {0, 1, 4095, 4096, 4097, 8191, 8192, INT32_MAX - 2,
            1, 3, 4095, 4096, 4097, 8000, 8192, INT32_MAX - 1,
            4095, 4096, 8191, 8192, 12287, 12288, INT32_MAX - 1};
        float bv[] = {1, -1, 2, 3, 4, 0, 7, 1, -1, 2, 2, 3, 4, 1, 7, 2, 2, 3, 4, 5, 6, 7, 8};
        rvsp_csr_matrix_t a = {5, 4, 8, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t b = {4, INT32_MAX, 23, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        exercise(&a, &b, 1);
        if (hardware.openmp) exercise(&a, &b, 3);
    }
    {
        /* Dense spans cross window boundaries; scattered spans need gathers.
         * Odd lengths exercise VL tails at every tested VLEN. */
        int32_t ar[] = {0, 4, 7}, ac[] = {0, 1, 2, 3, 0, 2, 3};
        float av[] = {1, -1, 2, 3, 0, 3, -1};
        int32_t br[] = {0, 129, 262, 329, 458}, bc[458]; float bv[458];
        for (int p = 0; p < 129; ++p) bc[p] = 4033 + p;
        for (int p = 0; p < 133; ++p) bc[129 + p] = p * 25;
        for (int p = 0; p < 67; ++p) bc[262 + p] = 8192 + p * 3;
        for (int p = 0; p < 129; ++p) bc[329 + p] = INT32_MAX - 129 + p;
        for (int p = 0; p < 458; ++p) bv[p] = (float)(p % 9 - 4) * .25f;
        rvsp_csr_matrix_t a = {2, 4, 7, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t b = {4, INT32_MAX, 458, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        exercise(&a, &b, 1);
    }
    {
        int32_t ar[] = {0, 2}, ac[] = {0, 1}, br[] = {0, 0, 0}; float av[] = {1, 2};
        rvsp_csr_matrix_t a = {1, 2, 2, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t b = {2, INT32_MAX, 0, br, NULL, NULL, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        exercise(&a, &b, 1);
    }
    {
        /* Stored zero products remain arithmetic, unlike absent/padded entries. */
        int32_t ar[] = {0, 2}, ac[] = {0, 1}, br[] = {0, 3, 6};
        int32_t bc[] = {4095, 4096, 8192, 4095, 4096, 8192};
        float av[] = {0, 1}, bv[] = {INFINITY, 2, NAN, 3, INFINITY, 5};
        rvsp_csr_matrix_t a = {1, 2, 2, ar, ac, av, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t b = {2, 9000, 6, br, bc, bv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        exercise(&a, &b, 1);
    }
    puts("Window-local scalar/RVV SpGEMM boundaries, tails, reuse and bounded scratch: PASS");
    return 0;
}
