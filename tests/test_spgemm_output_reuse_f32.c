/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Regression tests for reusing and aliasing the output of rvsp_spgemm_csr().
 */

#include <math.h>
#include <stdio.h>

#include "rv_sparse.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what)
{
    checks++;
    if (!cond)
    {
        failures++;
        printf("    FAIL  %s\n", what);
    }
}

static int float_equal(float a, float b)
{
    return fabsf(a - b) < 1e-5f;
}

static int create_inputs(rvsp_csr_matrix_t *A, rvsp_csr_matrix_t *B)
{
    static int32_t a_row_ptr[] = {0, 2, 3};
    static int32_t a_col_idx[] = {0, 1, 1};
    static float a_values[] = {1.0f, 2.0f, 3.0f};

    static int32_t b_row_ptr[] = {0, 1, 2};
    static int32_t b_col_idx[] = {0, 1};
    static float b_values[] = {4.0f, 5.0f};

    rvsp_status_t status;

    status = rvsp_csr_create(
        A, 2, 2, 3,
        a_row_ptr, a_col_idx, a_values,
        RVSP_DTYPE_FP32);
    check(status == RVSP_SUCCESS, "create A");

    if (status != RVSP_SUCCESS)
    {
        rvsp_csr_destroy(A);
        rvsp_csr_destroy(B);
        return 0;
    }

    status = rvsp_csr_create(
        B, 2, 2, 2,
        b_row_ptr, b_col_idx, b_values,
        RVSP_DTYPE_FP32);
    check(status == RVSP_SUCCESS, "create B");

    if (status != RVSP_SUCCESS)
    {
        rvsp_csr_destroy(A);
        rvsp_csr_destroy(B);
        return 0;
    }

    return 1;
}

static void check_result(const rvsp_csr_matrix_t *C, const char *prefix)
{
    check(C->rows == 2, prefix);
    check(C->cols == 2, prefix);
    check(C->nnz == 3, prefix);

    check(C->row_ptr[0] == 0 &&
              C->row_ptr[1] == 2 &&
              C->row_ptr[2] == 3,
          prefix);

    check(C->col_idx[0] == 0 &&
              C->col_idx[1] == 1 &&
              C->col_idx[2] == 1,
          prefix);

    const float *values = (const float *)C->values;
    check(float_equal(values[0], 4.0f), prefix);
    check(float_equal(values[1], 10.0f), prefix);
    check(float_equal(values[2], 15.0f), prefix);
}

static void test_output_aliases_a(const rvsp_spgemm_options_t *options)
{
    rvsp_csr_matrix_t A = {0};
    rvsp_csr_matrix_t B = {0};

    if (!create_inputs(&A, &B))
    {
        return;
    }

    rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &A, options);
    check(status == RVSP_SUCCESS, "C aliases A");

    if (status == RVSP_SUCCESS)
    {
        check_result(&A, "C == A result");
    }

    rvsp_csr_destroy(&A);
    rvsp_csr_destroy(&B);
}

static void test_output_aliases_b(const rvsp_spgemm_options_t *options)
{
    rvsp_csr_matrix_t A = {0};
    rvsp_csr_matrix_t B = {0};

    if (!create_inputs(&A, &B))
    {
        return;
    }

    rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &B, options);
    check(status == RVSP_SUCCESS, "C aliases B");

    if (status == RVSP_SUCCESS)
    {
        check_result(&B, "C == B result");
    }

    rvsp_csr_destroy(&A);
    rvsp_csr_destroy(&B);
}

int main(void)
{
    rvsp_csr_matrix_t A = {0};
    rvsp_csr_matrix_t B = {0};
    rvsp_csr_matrix_t C = {0};

    rvsp_spgemm_options_t options = {
        .backend = RVSP_BACKEND_SCALAR,
        .input_dtype = RVSP_DTYPE_FP32,
        .output_dtype = RVSP_DTYPE_FP32};

    if (!create_inputs(&A, &B))
    {
        printf("test_spgemm_output_reuse_f32: %d checks, %d failures\n",
               checks, failures);
        return 1;
    }

    rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &C, &options);
    check(status == RVSP_SUCCESS, "first SpGEMM call");

    if (status == RVSP_SUCCESS)
    {
        check_result(&C, "first result");
    }

    /* Reuse the same owned output matrix. */
    status = rvsp_spgemm_csr(&A, &B, &C, &options);
    check(status == RVSP_SUCCESS, "reuse output");

    if (status == RVSP_SUCCESS)
    {
        check_result(&C, "reused result");
    }

    rvsp_csr_destroy(&C);
    rvsp_csr_destroy(&A);
    rvsp_csr_destroy(&B);

    test_output_aliases_a(&options);
    test_output_aliases_b(&options);

    printf("test_spgemm_output_reuse_f32: %d checks, %d failures\n",
           checks, failures);

    return failures ? 1 : 0;
}
