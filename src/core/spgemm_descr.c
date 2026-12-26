/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * Two-phase SpGEMM API that computes the structure once and reuses it across
 * numeric multiplies with the same sparsity pattern.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "rv_sparse.h"
#include "../kernels/spgemm/rvsp_spgemm.h"
#include "../kernels/spgemm/rvsp_common.h"

struct rvsp_spgemm_descr
{
    rvsp_spgemm_algo_t algo;
    int estimated;

    /* Structure computed during work_estimation. */
    int32_t *c_row_ptr;
    int32_t c_nnz;
    int64_t *op_counts;

    /* The C->col_idx the most recent fill wrote into, for reuse detection. */
    const int32_t *filled_into;

    /* Input dimensions captured at estimation, checked again at compute. */
    int32_t a_rows, a_cols, a_nnz;
    int32_t b_rows, b_cols, b_nnz;

    size_t workspace_bytes;
};

typedef void (*rvsp_numeric_fn)(RVSP_NUMERIC_PARAMS);

/* Vector strategies resolve to NULL on a non-vector build, which surfaces as
 * RVSP_ERROR_UNSUPPORTED_BACKEND to the caller. */
static rvsp_numeric_fn numeric_for(rvsp_spgemm_algo_t algo)
{
    switch (algo)
    {
    case RVSP_SPGEMM_ALGO_DEFAULT:
        return rvsp_spgemm_scalar_f32_numeric;

#if defined(__riscv_vector)
    case RVSP_SPGEMM_ALGO_RVV:
        return rvsp_spgemm_rvv_f32_numeric;

    case RVSP_SPGEMM_ALGO_CONTIG:
        return rvsp_spgemm_contig_f32_numeric;

    case RVSP_SPGEMM_ALGO_ADAPTIVE:
        return rvsp_spgemm_adaptive_f32_numeric;
#endif

    default:
        return NULL;
    }
}

rvsp_status_t rvsp_spgemm_descr_create(rvsp_spgemm_descr_t *descr)
{
    if (descr == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    *descr = NULL;

    struct rvsp_spgemm_descr *d =
        (struct rvsp_spgemm_descr *)calloc(1, sizeof(*d));

    if (d == NULL)
    {
        return RVSP_ERROR_ALLOCATION_FAILED;
    }

    d->algo = RVSP_SPGEMM_ALGO_DEFAULT;

    *descr = d;

    return RVSP_SUCCESS;
}

void rvsp_spgemm_descr_destroy(rvsp_spgemm_descr_t descr)
{
    if (descr == NULL)
    {
        return;
    }

    free(descr->c_row_ptr);
    free(descr->op_counts);
    free(descr);
}

rvsp_status_t rvsp_spgemm_set_algo(rvsp_spgemm_descr_t descr,
                                   rvsp_spgemm_algo_t algo)
{
    if (descr == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    /* The algorithm is baked into the estimated structure, so it cannot change
     * afterward. */
    if (descr->estimated)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    if (numeric_for(algo) == NULL)
    {
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    }

    descr->algo = algo;

    return RVSP_SUCCESS;
}

/* Marks the cached column structure stale, forcing the next compute to refill.
 * Call this when the output's col_idx storage is replaced. */
void rvsp_spgemm_invalidate_structure(rvsp_spgemm_descr_t descr)
{
    if (descr != NULL)
    {
        descr->filled_into = NULL;
    }
}

static rvsp_status_t check_operand(const rvsp_csr_matrix_t *M)
{
    if (M == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (M->row_ptr == NULL || M->col_idx == NULL || M->values == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (M->dtype != RVSP_DTYPE_FP32)
    {
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    }

    if (M->rows <= 0 || M->cols <= 0 || M->nnz < 0)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    return RVSP_SUCCESS;
}

typedef struct
{
    const void *ptr;
    size_t bytes;
} rvsp_buf_range_t;

static int ranges_overlap(rvsp_buf_range_t a, rvsp_buf_range_t b)
{
    if (a.bytes == 0 || b.bytes == 0)
    {
        return 0;
    }

    const uintptr_t a0 = (uintptr_t)a.ptr;
    const uintptr_t b0 = (uintptr_t)b.ptr;

    return (a0 < b0) ? (b0 - a0 < a.bytes) : (a0 - b0 < b.bytes);
}

/* Rejects output/workspace aliasing against inputs or each other.
 * The symbolic and numeric kernels declare these pointers RVSP_RESTRICT and
 * mutate C->row_ptr, C->col_idx, C->values, and workspace during execution.
 * A and B may alias each other (e.g. A * A). */
static int has_buffer_alias(const rvsp_csr_matrix_t *A,
                            const rvsp_csr_matrix_t *B,
                            const rvsp_csr_matrix_t *C,
                            const void *workspace,
                            size_t ws_bytes,
                            int32_t c_nnz)
{
    if (C == A || C == B)
    {
        return 1;
    }

    const rvsp_buf_range_t writable[4] = {
        {C->row_ptr, ((size_t)C->rows + 1) * sizeof(int32_t)},
        {C->col_idx, (size_t)c_nnz * sizeof(int32_t)},
        {C->values, (size_t)c_nnz * sizeof(float)},
        {workspace, ws_bytes},
    };

    const rvsp_buf_range_t inputs[6] = {
        {A->row_ptr, ((size_t)A->rows + 1) * sizeof(int32_t)},
        {A->col_idx, (size_t)A->nnz * sizeof(int32_t)},
        {A->values, (size_t)A->nnz * sizeof(float)},
        {B->row_ptr, ((size_t)B->rows + 1) * sizeof(int32_t)},
        {B->col_idx, (size_t)B->nnz * sizeof(int32_t)},
        {B->values, (size_t)B->nnz * sizeof(float)},
    };

    for (size_t i = 0; i < 4; i++)
    {
        for (size_t j = i + 1; j < 4; j++)
        {
            if (ranges_overlap(writable[i], writable[j]))
            {
                return 1;
            }
        }

        for (size_t j = 0; j < 6; j++)
        {
            if (ranges_overlap(writable[i], inputs[j]))
            {
                return 1;
            }
        }
    }

    return 0;
}

rvsp_status_t rvsp_spgemm_work_estimation(rvsp_spgemm_descr_t descr,
                                          const rvsp_csr_matrix_t *A,
                                          const rvsp_csr_matrix_t *B,
                                          size_t *workspace_bytes,
                                          int32_t *c_nnz_out)
{
    if (descr == NULL || workspace_bytes == NULL || c_nnz_out == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    rvsp_status_t status = check_operand(A);
    if (status != RVSP_SUCCESS)
    {
        return status;
    }

    status = check_operand(B);
    if (status != RVSP_SUCCESS)
    {
        return status;
    }

    if (A->cols != B->rows)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    /* Re-estimating discards any structure from a previous call. */
    free(descr->c_row_ptr);
    free(descr->op_counts);
    descr->c_row_ptr = NULL;
    descr->op_counts = NULL;
    descr->filled_into = NULL;
    descr->estimated = 0;
    descr->c_nnz = 0;

    void *count_ws = malloc(rvsp_count_ws_bytes(B->cols));
    int32_t *c_row_ptr =
        (int32_t *)calloc((size_t)A->rows + 1, sizeof(int32_t));
    int64_t *op_counts =
        (int64_t *)malloc((size_t)A->rows * sizeof(int64_t));

    if (count_ws == NULL || c_row_ptr == NULL || op_counts == NULL)
    {
        free(count_ws);
        free(c_row_ptr);
        free(op_counts);
        return RVSP_ERROR_ALLOCATION_FAILED;
    }

    rvsp_ws_t ws;
    rvsp_count_ws_bind(&ws, count_ws, B->cols);

    memset(ws.mark, 0, (size_t)B->cols * sizeof(uint8_t));

    int64_t total_nnz = 0;

    status = rvsp_symbolic_count(A->rows,
                                 A->row_ptr, A->col_idx,
                                 B->row_ptr, B->col_idx,
                                 ws.mark, ws.touched,
                                 c_row_ptr,
                                 op_counts,
                                 &total_nnz);

    free(count_ws);

    if (status != RVSP_SUCCESS)
    {
        free(c_row_ptr);
        free(op_counts);
        return status;
    }

    descr->c_row_ptr = c_row_ptr;
    descr->op_counts = op_counts;
    descr->c_nnz = (int32_t)total_nnz;

    descr->a_rows = A->rows;
    descr->a_cols = A->cols;
    descr->a_nnz = A->nnz;
    descr->b_rows = B->rows;
    descr->b_cols = B->cols;
    descr->b_nnz = B->nnz;

    descr->workspace_bytes = rvsp_compute_ws_bytes(B->cols);
    descr->estimated = 1;

    *workspace_bytes = descr->workspace_bytes;
    *c_nnz_out = descr->c_nnz;

    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_spgemm_compute(rvsp_spgemm_descr_t descr,
                                  const rvsp_csr_matrix_t *A,
                                  const rvsp_csr_matrix_t *B,
                                  rvsp_csr_matrix_t *C,
                                  void *workspace)
{
    if (descr == NULL || C == NULL || workspace == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (!descr->estimated)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    rvsp_status_t status = check_operand(A);
    if (status != RVSP_SUCCESS)
    {
        return status;
    }

    status = check_operand(B);
    if (status != RVSP_SUCCESS)
    {
        return status;
    }

    /* Dimensions must match the ones the structure was estimated from,
     * otherwise the cached c_row_ptr does not describe this product. */
    if (A->rows != descr->a_rows || A->cols != descr->a_cols ||
        A->nnz != descr->a_nnz ||
        B->rows != descr->b_rows || B->cols != descr->b_cols ||
        B->nnz != descr->b_nnz)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    if (C->row_ptr == NULL || C->col_idx == NULL || C->values == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (C->dtype != RVSP_DTYPE_FP32)
    {
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    }

    if (C->rows != descr->a_rows || C->cols != descr->b_cols)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    if (C->nnz < descr->c_nnz)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    if (has_buffer_alias(A, B, C, workspace, descr->workspace_bytes,
                         descr->c_nnz))
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    const rvsp_numeric_fn numeric = numeric_for(descr->algo);

    if (numeric == NULL)
    {
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    }

    rvsp_ws_t ws;
    rvsp_compute_ws_bind(&ws, workspace, descr->b_cols);

    memcpy(C->row_ptr, descr->c_row_ptr,
           ((size_t)descr->a_rows + 1) * sizeof(int32_t));

    /* Skip the fill when this same output buffer already holds the structure.
     * The caller signals a replaced buffer via rvsp_spgemm_invalidate_structure. */
    if (descr->filled_into != C->col_idx)
    {
        memset(ws.mark, 0, (size_t)descr->b_cols * sizeof(uint8_t));

        rvsp_symbolic_fill(descr->a_rows, descr->b_cols,
                           A->row_ptr, A->col_idx,
                           B->row_ptr, B->col_idx,
                           ws.mark, ws.scratch,
                           descr->c_row_ptr, C->col_idx);

        descr->filled_into = C->col_idx;
    }

    memset(ws.acc, 0, (size_t)descr->b_cols * sizeof(float));

    numeric(descr->a_rows,
            A->row_ptr, A->col_idx, (const float *)A->values,
            B->row_ptr, B->col_idx, (const float *)B->values,
            ws.acc,
            descr->c_row_ptr, C->col_idx, (float *)C->values);

    C->nnz = descr->c_nnz;
    C->format = RVSP_FORMAT_CSR;

    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_spgemm_get_op_counts(rvsp_spgemm_descr_t descr,
                                        int64_t *op_counts_out,
                                        int32_t n)
{
    if (descr == NULL || op_counts_out == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (!descr->estimated || descr->op_counts == NULL)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    if (n < descr->a_rows)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    memcpy(op_counts_out, descr->op_counts,
           (size_t)descr->a_rows * sizeof(int64_t));

    return RVSP_SUCCESS;
}
