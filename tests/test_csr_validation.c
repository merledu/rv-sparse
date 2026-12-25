/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Canonical CSR validation on the public SpGEMM path.
 *
 * row_ptr[rows] is the upper bound the kernels use to walk col_idx, so it
 * must match nnz. A matrix where it does not must be rejected before any
 * kernel runs.
 */

#include <stdio.h>

#include "rv_sparse.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what)
{
    checks++;
    printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond)
    {
        failures++;
    }
}

static rvsp_spgemm_options_t scalar_options(void)
{
    rvsp_spgemm_options_t o = {
        .backend = RVSP_BACKEND_SCALAR,
        .input_dtype = RVSP_DTYPE_FP32,
        .output_dtype = RVSP_DTYPE_FP32,
    };
    return o;
}

int main(void)
{
    /* B: 3x1, one entry in row 0. */
    int32_t b_row_ptr[] = {0, 1, 1, 1};
    int32_t b_col_idx[] = {0};
    float b_values[] = {1.0f};

    rvsp_csr_matrix_t B = {3, 1, 1, b_row_ptr, b_col_idx, b_values,
                           RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_spgemm_options_t opt = scalar_options();

    printf("row_ptr beyond nnz\n");
    {
        /* A: 1x3 with nnz = 1, but row_ptr claims 3 entries. col_idx is
         * exactly nnz long, so reading further is out of bounds. */
        int32_t a_row_ptr[] = {0, 3};
        int32_t a_col_idx[] = {0};
        float a_values[] = {1.0f};

        rvsp_csr_matrix_t A = {1, 3, 1, a_row_ptr, a_col_idx, a_values,
                               RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t C = {0};

        check(rvsp_spgemm_csr(&A, &B, &C, &opt) == RVSP_ERROR_INVALID_CSR,
              "spgemm_csr rejects row_ptr[rows] > nnz");

        if (C.row_ptr != NULL)
        {
            rvsp_csr_destroy(&C);
        }
    }

    printf("\nrow_ptr shorter than nnz\n");
    {
        /* The mirror case: row_ptr only describes 1 entry while nnz says 2. */
        int32_t a_row_ptr[] = {0, 1};
        int32_t a_col_idx[] = {0, 2};
        float a_values[] = {1.0f, 2.0f};

        rvsp_csr_matrix_t A = {1, 3, 2, a_row_ptr, a_col_idx, a_values,
                               RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t C = {0};

        check(rvsp_spgemm_csr(&A, &B, &C, &opt) == RVSP_ERROR_INVALID_CSR,
              "spgemm_csr rejects row_ptr[rows] < nnz");

        if (C.row_ptr != NULL)
        {
            rvsp_csr_destroy(&C);
        }
    }

    printf("\nvalid matrix still works\n");
    {
        int32_t a_row_ptr[] = {0, 2};
        int32_t a_col_idx[] = {0, 2};
        float a_values[] = {1.0f, 2.0f};

        rvsp_csr_matrix_t A = {1, 3, 2, a_row_ptr, a_col_idx, a_values,
                               RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t C = {0};

        check(rvsp_spgemm_csr(&A, &B, &C, &opt) == RVSP_SUCCESS,
              "a consistent matrix is still accepted");

        if (C.row_ptr != NULL)
        {
            rvsp_csr_destroy(&C);
        }
    }

    printf("\ntest_csr_validation: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
