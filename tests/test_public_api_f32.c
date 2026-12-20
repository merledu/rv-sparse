/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Matrix lifecycle, validation, and the one-shot rvsp_spgemm_csr entry point.
 *
 * The descriptor API has its own test. This one covers the functions a new
 * user reaches first, including the inputs they are supposed to reject.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rv_sparse.h"
#include "csr_fixtures.h"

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

static void describe(const rvsp_fx_csr_t *m, rvsp_csr_matrix_t *out)
{
    out->rows = m->rows;
    out->cols = m->cols;
    out->nnz = m->nnz;
    out->row_ptr = (int32_t *)m->row_ptr;
    out->col_idx = (int32_t *)m->col_idx;
    out->values = (void *)m->values;
    out->dtype = RVSP_DTYPE_FP32;
    out->format = RVSP_FORMAT_CSR;
    out->owns_data = 0;
}

static int matches(const rvsp_csr_matrix_t *C, const rvsp_fx_csr_t *want)
{
    if (C->rows != want->rows || C->cols != want->cols ||
        C->nnz != want->nnz)
    {
        return 0;
    }

    for (int32_t i = 0; i <= want->rows; i++)
    {
        if (C->row_ptr[i] != want->row_ptr[i])
        {
            return 0;
        }
    }

    const float *values = (const float *)C->values;

    for (int32_t i = 0; i < want->nnz; i++)
    {
        if (C->col_idx[i] != want->col_idx[i] ||
            fabsf(values[i] - want->values[i]) > 1e-5f)
        {
            return 0;
        }
    }

    return 1;
}

static void test_create_and_validate(void)
{
    printf("create and validate\n");

    /* A = [1 2; 0 3] */
    int32_t rp[] = {0, 2, 3};
    int32_t ci[] = {0, 1, 1};
    float v[] = {1.0f, 2.0f, 3.0f};

    rvsp_csr_matrix_t A;

    check(rvsp_csr_create(&A, 2, 2, 3, rp, ci, v, RVSP_DTYPE_FP32)
              == RVSP_SUCCESS,
          "create accepts a canonical matrix");
    check(A.rows == 2 && A.cols == 2 && A.nnz == 3 &&
              A.row_ptr == rp && A.col_idx == ci && A.values == v,
          "create stores the caller's dimensions and arrays");
    check(A.owns_data == 0 && A.format == RVSP_FORMAT_CSR &&
              A.dtype == RVSP_DTYPE_FP32,
          "create does not take ownership");

    check(rvsp_csr_create(NULL, 2, 2, 3, rp, ci, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_NULL_POINTER,
          "create rejects NULL matrix");
    check(rvsp_csr_create(&A, 2, 2, 3, NULL, ci, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_NULL_POINTER,
          "create rejects NULL row_ptr");
    check(rvsp_csr_create(&A, 2, 2, 3, rp, NULL, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_NULL_POINTER,
          "create rejects NULL col_idx");
    check(rvsp_csr_create(&A, 2, 2, 3, rp, ci, NULL, RVSP_DTYPE_FP32)
              == RVSP_ERROR_NULL_POINTER,
          "create rejects NULL values");

    check(rvsp_csr_create(&A, 0, 2, 3, rp, ci, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_INVALID_ARGUMENT,
          "create rejects zero rows");
    check(rvsp_csr_create(&A, 2, 0, 3, rp, ci, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_INVALID_ARGUMENT,
          "create rejects zero columns");
    check(rvsp_csr_create(&A, 2, 2, -1, rp, ci, v, RVSP_DTYPE_FP32)
              == RVSP_ERROR_INVALID_ARGUMENT,
          "create rejects negative nnz");

    check(rvsp_csr_validate(NULL) == RVSP_ERROR_NULL_POINTER,
          "validate rejects NULL");

    {
        int32_t bad_rp[] = {1, 2, 3};
        rvsp_csr_matrix_t M = A;
        M.row_ptr = bad_rp;
        check(rvsp_csr_validate(&M) == RVSP_ERROR_INVALID_CSR,
              "validate rejects row_ptr[0] != 0");
    }
    {
        rvsp_csr_matrix_t M = A;
        M.nnz = 2;
        check(rvsp_csr_validate(&M) == RVSP_ERROR_INVALID_CSR,
              "validate rejects row_ptr[rows] != nnz");
    }
    {
        int32_t bad_rp[] = {0, 3, 2};
        int32_t bad_ci[] = {0, 1, 1};
        rvsp_csr_matrix_t M = A;
        M.row_ptr = bad_rp;
        M.col_idx = bad_ci;
        M.nnz = 2;
        check(rvsp_csr_validate(&M) == RVSP_ERROR_INVALID_CSR,
              "validate rejects a decreasing row_ptr");
    }
    {
        int32_t bad_ci[] = {0, 2, 1};
        rvsp_csr_matrix_t M = A;
        M.col_idx = bad_ci;
        check(rvsp_csr_validate(&M) == RVSP_ERROR_INVALID_CSR,
              "validate rejects a column past the last one");
    }
    {
        int32_t bad_ci[] = {0, -1, 1};
        rvsp_csr_matrix_t M = A;
        M.col_idx = bad_ci;
        check(rvsp_csr_validate(&M) == RVSP_ERROR_INVALID_CSR,
              "validate rejects a negative column");
    }
    {
        /* Documented: validate does not check ordering. rvsp_spgemm_csr does. */
        int32_t unsorted_ci[] = {1, 0, 1};
        rvsp_csr_matrix_t M = A;
        M.col_idx = unsorted_ci;
        check(rvsp_csr_validate(&M) == RVSP_SUCCESS,
              "validate accepts unsorted columns, as documented");
    }
}

static void test_spgemm_fixtures(void)
{
    printf("\nspgemm_csr on the shared fixtures\n");

    const rvsp_fx_pair_t *all = rvsp_fx_all();

    for (int f = 0; f < rvsp_fx_count(); f++)
    {
        const rvsp_fx_pair_t *fx = &all[f];
        rvsp_csr_matrix_t A;
        rvsp_csr_matrix_t B;
        rvsp_csr_matrix_t C = {0};
        char what[96];

        describe(&fx->a, &A);
        describe(&fx->b, &B);

        rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &C, NULL);

        snprintf(what, sizeof(what), "%-10s default options give A * B",
                 fx->name);
        check(status == RVSP_SUCCESS && matches(&C, &fx->c), what);

        snprintf(what, sizeof(what), "%-10s C owns its arrays", fx->name);
        check(C.owns_data == 1, what);

        rvsp_csr_destroy(&C);
    }
}

static void test_spgemm_options(void)
{
    printf("\nspgemm_csr options\n");

    const rvsp_fx_pair_t *fx = &rvsp_fx_all()[0];
    rvsp_csr_matrix_t A;
    rvsp_csr_matrix_t B;
    describe(&fx->a, &A);
    describe(&fx->b, &B);

    {
        rvsp_spgemm_options_t opt = {RVSP_BACKEND_SCALAR,
                                     RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
        rvsp_csr_matrix_t C = {0};
        check(rvsp_spgemm_csr(&A, &B, &C, &opt) == RVSP_SUCCESS &&
                  matches(&C, &fx->c),
              "explicit scalar backend");
        rvsp_csr_destroy(&C);
    }
    {
        rvsp_spgemm_options_t opt = {RVSP_BACKEND_SCALAR_UNROLL4,
                                     RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
        rvsp_csr_matrix_t C = {0};
        check(rvsp_spgemm_csr(&A, &B, &C, &opt) == RVSP_SUCCESS &&
                  matches(&C, &fx->c),
              "unroll4 backend is an alias for scalar");
        rvsp_csr_destroy(&C);
    }
    {
        rvsp_spgemm_options_t opt = {RVSP_BACKEND_RVV_INTRINSICS,
                                     RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
        rvsp_csr_matrix_t C = {0};
        rvsp_status_t status = rvsp_spgemm_csr(&A, &B, &C, &opt);
#if defined(__riscv_vector)
        check(status == RVSP_SUCCESS && matches(&C, &fx->c),
              "rvv backend gives A * B on a vector build");
#else
        check(status == RVSP_ERROR_UNSUPPORTED_BACKEND,
              "rvv backend is unsupported on a non-vector build");
#endif
        rvsp_csr_destroy(&C);
    }
    {
        rvsp_spgemm_options_t opt = {RVSP_BACKEND_SCALAR,
                                     RVSP_DTYPE_INT32, RVSP_DTYPE_INT32};
        rvsp_csr_matrix_t C = {0};
        check(rvsp_spgemm_csr(&A, &B, &C, &opt)
                  == RVSP_ERROR_UNSUPPORTED_BACKEND,
              "unsupported dtype combination is rejected");
    }
}

static void test_spgemm_rejects(void)
{
    printf("\nspgemm_csr rejects bad input\n");

    const rvsp_fx_pair_t *all = rvsp_fx_all();
    rvsp_csr_matrix_t A;
    rvsp_csr_matrix_t B;
    describe(&all[0].a, &A);
    describe(&all[0].b, &B);

    rvsp_csr_matrix_t C = {0};

    check(rvsp_spgemm_csr(NULL, &B, &C, NULL) == RVSP_ERROR_NULL_POINTER,
          "NULL A");
    check(rvsp_spgemm_csr(&A, NULL, &C, NULL) == RVSP_ERROR_NULL_POINTER,
          "NULL B");
    check(rvsp_spgemm_csr(&A, &B, NULL, NULL) == RVSP_ERROR_NULL_POINTER,
          "NULL C");

    {
        /* A is 2 x 2, the scattered fixture's B is 1 x 20. */
        rvsp_csr_matrix_t wide;
        describe(&all[4].b, &wide);
        check(rvsp_spgemm_csr(&A, &wide, &C, NULL)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "inner dimensions that do not match");
    }
    {
        rvsp_csr_matrix_t M = A;
        M.dtype = RVSP_DTYPE_FP64;
        check(rvsp_spgemm_csr(&M, &B, &C, NULL)
                  == RVSP_ERROR_UNSUPPORTED_DTYPE,
              "fp64 matrix with fp32 options");
    }

    /* The one-shot path checks for canonical CSR before the unchecked kernel. */
    {
        int32_t ci[] = {1, 0, 1};
        rvsp_csr_matrix_t M = A;
        M.col_idx = ci;
        check(rvsp_spgemm_csr(&M, &B, &C, NULL) == RVSP_ERROR_INVALID_CSR,
              "unsorted columns in A");
    }
    {
        int32_t ci[] = {0, 0, 1};
        rvsp_csr_matrix_t M = A;
        M.col_idx = ci;
        check(rvsp_spgemm_csr(&M, &B, &C, NULL) == RVSP_ERROR_INVALID_CSR,
              "duplicate column in A");
    }
    {
        int32_t ci[] = {0, 7};
        rvsp_csr_matrix_t M = B;
        M.col_idx = ci;
        check(rvsp_spgemm_csr(&A, &M, &C, NULL) == RVSP_ERROR_INVALID_CSR,
              "column out of range in B");
    }
    {
        int32_t rp[] = {0, 2, 1};
        rvsp_csr_matrix_t M = A;
        M.row_ptr = rp;
        check(rvsp_spgemm_csr(&M, &B, &C, NULL) == RVSP_ERROR_INVALID_CSR,
              "decreasing row_ptr in A");
    }

    check(C.row_ptr == NULL && C.col_idx == NULL && C.values == NULL &&
              C.owns_data == 0,
          "C is left untouched when the call fails");
}

static void test_destroy_and_strings(void)
{
    printf("\ndestroy and status strings\n");

    rvsp_csr_matrix_t C = {0};
    const rvsp_fx_pair_t *fx = &rvsp_fx_all()[0];
    rvsp_csr_matrix_t A;
    rvsp_csr_matrix_t B;
    describe(&fx->a, &A);
    describe(&fx->b, &B);

    rvsp_spgemm_csr(&A, &B, &C, NULL);
    rvsp_csr_destroy(&C);
    check(C.row_ptr == NULL && C.col_idx == NULL && C.values == NULL &&
              C.rows == 0 && C.cols == 0 && C.nnz == 0 && C.owns_data == 0,
          "destroy releases an owned matrix and clears it");

    rvsp_csr_destroy(NULL);
    check(1, "destroy accepts NULL");

    const rvsp_status_t codes[] = {
        RVSP_SUCCESS,
        RVSP_ERROR_NULL_POINTER,
        RVSP_ERROR_INVALID_ARGUMENT,
        RVSP_ERROR_INVALID_CSR,
        RVSP_ERROR_UNSUPPORTED_DTYPE,
        RVSP_ERROR_UNSUPPORTED_BACKEND,
        RVSP_ERROR_ALLOCATION_FAILED,
    };
    const int n = (int)(sizeof(codes) / sizeof(codes[0]));
    const char *unknown = rvsp_status_to_string((rvsp_status_t)-99);

    int named = 1;
    int distinct = 1;

    for (int i = 0; i < n; i++)
    {
        const char *s = rvsp_status_to_string(codes[i]);
        named = named && s != NULL && strcmp(s, unknown) != 0;

        for (int j = 0; j < i; j++)
        {
            distinct = distinct &&
                       strcmp(s, rvsp_status_to_string(codes[j])) != 0;
        }
    }

    check(named, "every status code has a name");
    check(distinct, "status names are distinct");
    check(strcmp(unknown, "unknown error") == 0,
          "an unknown code maps to \"unknown error\"");
}

int main(void)
{
    test_create_and_validate();
    test_spgemm_fixtures();
    test_spgemm_options();
    test_spgemm_rejects();
    test_destroy_and_strings();

    printf("\ntest_public_api_f32: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
