#include <stdio.h>
#include "rv_sparse.h"

static int checks = 0;
static int failures = 0;

static void check(rvsp_status_t got, rvsp_status_t expected,
                  const char *name)
{
    checks++;

    if (got != expected)
    {
        failures++;
        printf("FAIL: %s (got %d, expected %d)\n",
               name, got, expected);
    }
}

int main(void)
{
    int32_t rp_valid[] = {0, 2, 3};
    int32_t ci_valid[] = {0, 1, 2};
    float values[] = {1.0f, 2.0f, 3.0f};

    rvsp_csr_matrix_t A = {
        .rows = 2,
        .cols = 3,
        .nnz = 3,
        .row_ptr = rp_valid,
        .col_idx = ci_valid,
        .values = values,
        .dtype = RVSP_DTYPE_FP32,
        .format = RVSP_FORMAT_CSR,
        .owns_data = 0
    };

    check(rvsp_csr_validate(&A), RVSP_SUCCESS,
          "valid CSR");

    int32_t empty_rp[] = {0, 0, 0};
    int32_t dummy_col = 0;
    float dummy_value = 0.0f;

    A.rows = 2;
    A.cols = 3;
    A.nnz = 0;
    A.row_ptr = empty_rp;
    A.col_idx = &dummy_col;
    A.values = &dummy_value;

    check(rvsp_csr_validate(&A), RVSP_SUCCESS,
          "zero-NNZ CSR with non-NULL arrays");

    A.col_idx = NULL;
    A.values = &dummy_value;

    check(rvsp_csr_validate(&A), RVSP_ERROR_NULL_POINTER,
          "NULL col_idx");

    A.col_idx = &dummy_col;
    A.values = NULL;

    check(rvsp_csr_validate(&A), RVSP_ERROR_NULL_POINTER,
          "NULL values");

    A.col_idx = NULL;
    A.values = NULL;

    check(rvsp_csr_validate(&A), RVSP_ERROR_NULL_POINTER,
          "NULL col_idx and values");

    check(rvsp_csr_validate(NULL), RVSP_ERROR_NULL_POINTER,
          "NULL matrix");

    A.row_ptr = NULL;
    check(rvsp_csr_validate(&A), RVSP_ERROR_NULL_POINTER,
          "NULL row_ptr");

    A.row_ptr = empty_rp;
    A.col_idx = &dummy_col;
    A.values = &dummy_value;
    A.rows = 0;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_ARGUMENT,
          "zero rows");

    A.rows = 2;
    A.nnz = 1;
    int32_t bad_start[] = {1, 1, 1};
    A.row_ptr = bad_start;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_CSR,
          "invalid first row pointer");

    int32_t bad_end[] = {0, 0, 0};
    A.row_ptr = bad_end;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_CSR,
          "invalid final row pointer");

    int32_t decreasing[] = {0, 2, 1};
    A.row_ptr = decreasing;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_CSR,
          "decreasing row pointers");

    int32_t bad_col[] = {0, 3, 2};
    A.row_ptr = rp_valid;
    A.col_idx = bad_col;
    A.nnz = 3;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_CSR,
          "out-of-range column index");
    A.dtype = (rvsp_dtype_t)999;

    check(rvsp_csr_validate(&A), RVSP_ERROR_INVALID_ARGUMENT,
          "invalid dtype");

    int32_t create_rp[] = {0, 1};
    int32_t create_ci[] = {0};
    float create_values[] = {1.0f};

    rvsp_csr_matrix_t created;

    check(rvsp_csr_create(&created, 1, 1, 1,
                          create_rp, create_ci, create_values,
                          (rvsp_dtype_t)999),
          RVSP_ERROR_INVALID_ARGUMENT,
          "create with invalid dtype");

    printf("\ntest_csr_validate: %s (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
