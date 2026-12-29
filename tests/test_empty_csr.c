/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 */

#include <stdio.h>
#include <stdlib.h>

#include "rv_sparse.h"

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #expr); \
    exit(EXIT_FAILURE); \
} } while (0)

static void check_empty(const rvsp_csr_matrix_t *C, rvsp_dtype_t dtype)
{
    CHECK(C->rows == 2 && C->cols == 2 && C->nnz == 0);
    CHECK(C->dtype == dtype && C->format == RVSP_FORMAT_CSR);
    CHECK(rvsp_csr_validate(C) == RVSP_SUCCESS);
    CHECK(C->row_ptr[0] == 0 && C->row_ptr[1] == 0 && C->row_ptr[2] == 0);
}

static void check_products(rvsp_backend_t backend, rvsp_dtype_t input, void *value)
{
    int32_t zeros[] = {0, 0, 0};
    int32_t rows[] = {0, 1, 1};
    int32_t col = 1;
    rvsp_csr_matrix_t empty, single, C;
    rvsp_dtype_t output = input == RVSP_DTYPE_INT8 ? RVSP_DTYPE_INT32 : input;
    rvsp_spgemm_options_t options = {backend, input, output};

    CHECK(rvsp_csr_create(&empty, 2, 2, 0, zeros, NULL, NULL, input) == RVSP_SUCCESS);
    CHECK(rvsp_csr_create(&single, 2, 2, 1, rows, &col, value, input) == RVSP_SUCCESS);
    CHECK(rvsp_spgemm_csr(&empty, &single, &C, &options) == RVSP_SUCCESS);
    check_empty(&C, output);
    rvsp_csr_destroy(&C);
    CHECK(rvsp_spgemm_csr(&single, &empty, &C, &options) == RVSP_SUCCESS);
    check_empty(&C, output);
    rvsp_csr_destroy(&C);
}

int main(void)
{
    float f32 = 2.0f;
    double f64 = 2.0;
    int8_t i8 = 2;
    check_products(RVSP_BACKEND_SCALAR, RVSP_DTYPE_FP32, &f32);
    check_products(RVSP_BACKEND_SCALAR, RVSP_DTYPE_FP64, &f64);
    check_products(RVSP_BACKEND_SCALAR, RVSP_DTYPE_INT8, &i8);
#ifdef __riscv_vector
    check_products(RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_FP32, &f32);
    check_products(RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_FP64, &f64);
    check_products(RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_INT8, &i8);
#endif

    int32_t rows[] = {0, 1, 1}, col = 1;
    int32_t out[] = {-1, -1, -1};
    rvsp_csr_matrix_t A, C = {.rows = 2, .cols = 2, .row_ptr = out, .dtype = RVSP_DTYPE_FP32};
    CHECK(rvsp_csr_create(&A, 2, 2, 0, NULL, NULL, NULL, RVSP_DTYPE_FP32) == RVSP_ERROR_NULL_POINTER);
    CHECK(rvsp_csr_create(&A, 2, 2, 0, rows, NULL, NULL, RVSP_DTYPE_FP32) == RVSP_ERROR_INVALID_CSR);
    CHECK(rvsp_csr_create(&A, 2, 2, 1, rows, NULL, &f32, RVSP_DTYPE_FP32) == RVSP_ERROR_NULL_POINTER);
    CHECK(rvsp_csr_create(&A, 2, 2, 1, rows, &col, NULL, RVSP_DTYPE_FP32) == RVSP_ERROR_NULL_POINTER);
    CHECK(rvsp_csr_create(&A, 2, 2, 1, rows, &col, &f32, RVSP_DTYPE_FP32) == RVSP_SUCCESS);

    /* A has only (0, 1), so A squared is empty even though neither operand is. */
    rvsp_spgemm_descr_t descr;
    size_t bytes;
    int32_t nnz;
    CHECK(rvsp_spgemm_descr_create(&descr) == RVSP_SUCCESS);
    CHECK(rvsp_spgemm_work_estimation(descr, &A, &A, &bytes, &nnz) == RVSP_SUCCESS);
    CHECK(nnz == 0);
    void *workspace = malloc(bytes);
    CHECK(rvsp_spgemm_compute(descr, &A, &A, &C, workspace) == RVSP_SUCCESS);
    check_empty(&C, RVSP_DTYPE_FP32);
    CHECK(rvsp_spgemm_compute(descr, &A, &A, &C, workspace) == RVSP_SUCCESS);
    check_empty(&C, RVSP_DTYPE_FP32);

    col = 0;
    CHECK(rvsp_spgemm_work_estimation(descr, &A, &A, &bytes, &nnz) == RVSP_SUCCESS);
    CHECK(nnz == 1);
    C.nnz = nnz;
    CHECK(rvsp_spgemm_compute(descr, &A, &A, &C, workspace) == RVSP_ERROR_NULL_POINTER);
    free(workspace);
    rvsp_spgemm_descr_destroy(descr);
    return EXIT_SUCCESS;
}
