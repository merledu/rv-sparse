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

#include <stdlib.h>
#include <string.h>

#include "rv_sparse.h"
#include "../kernels/spgemm/rvsp_spgemm.h"
#include "../kernels/spgemm/rvsp_common.h"
#include "kernel_registry.h"

struct rvsp_spgemm_descr
{
    rvsp_spgemm_algo_t algo;
    int estimated;

    /* Structure computed during work_estimation. */
    int32_t *c_row_ptr;
    int32_t *c_col_idx; /* Complete canonical output structure, owned by plan. */
    int32_t c_nnz;
    int64_t *op_counts;

    /* Input dimensions captured at estimation, checked again at compute. */
    int32_t a_rows, a_cols, a_nnz;
    int32_t b_rows, b_cols, b_nnz;

    size_t workspace_bytes;
    size_t workspace_limit;
    size_t sparse_capacity;
};

/* Vector strategies resolve to NULL on a non-vector build, which surfaces as
 * RVSP_ERROR_UNSUPPORTED_BACKEND to the caller. */
static rvsp_numeric_fn numeric_for(rvsp_spgemm_algo_t algo)
{
    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(algo);
    return rvsp_spgemm_kernel_available(algo) ? entry->numeric : NULL;
}

rvsp_status_t rvsp_spgemm_get_selected_kernel(rvsp_spgemm_descr_t descr,
                                             const rvsp_kernel_info_t **info,
                                             const char **reason)
{
    if (!descr || !info || !reason)
        return RVSP_ERROR_NULL_POINTER;
    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->algo);
    if (!entry)
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    *info = &entry->info;
    *reason = "Explicit algorithm selection (DEFAULT preserves scalar SPA)";
    return RVSP_SUCCESS;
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
    d->workspace_limit = SIZE_MAX;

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
    free(descr->c_col_idx);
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

    if (!rvsp_spgemm_kernel_available(algo))
    {
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    }

    descr->algo = algo;

    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_spgemm_set_workspace_limit(rvsp_spgemm_descr_t descr, size_t bytes)
{
    if (!descr) return RVSP_ERROR_NULL_POINTER;
    if (descr->estimated) return RVSP_ERROR_INVALID_ARGUMENT;
    descr->workspace_limit = bytes;
    return RVSP_SUCCESS;
}

/* Compatibility hook: every compute now copies the retained structure, so
 * replaced/recycled output buffers need no address-based lifetime tracking. */
void rvsp_spgemm_invalidate_structure(rvsp_spgemm_descr_t descr)
{
    (void)descr;
}

static rvsp_status_t check_operand(const rvsp_csr_matrix_t *M)
{
    if (M == NULL)
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (M->row_ptr == NULL ||
        (M->nnz > 0 && (M->col_idx == NULL || M->values == NULL)))
    {
        return RVSP_ERROR_NULL_POINTER;
    }

    if (M->dtype != RVSP_DTYPE_FP32)
    {
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    }

    if (M->rows < 0 || M->cols < 0 || M->nnz < 0 ||
        M->format != RVSP_FORMAT_CSR)
    {
        return RVSP_ERROR_INVALID_ARGUMENT;
    }

    return RVSP_SUCCESS;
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

    /* The preserved ei32 kernels cannot represent byte offsets >= 2^32. */
    if ((descr->algo == RVSP_SPGEMM_ALGO_RVV ||
         descr->algo == RVSP_SPGEMM_ALGO_ADAPTIVE) &&
        B->cols > INT32_C(1073741824))
        return RVSP_ERROR_UNSUPPORTED_BACKEND;

    status = rvsp_csr_validate_canonical(A);
    if (status != RVSP_SUCCESS)
        return status;
    status = rvsp_csr_validate_canonical(B);
    if (status != RVSP_SUCCESS)
        return status;

    /* Re-estimating discards any structure from a previous call. */
    free(descr->c_row_ptr);
    free(descr->c_col_idx);
    free(descr->op_counts);
    descr->c_row_ptr = NULL;
    descr->c_col_idx = NULL;
    descr->op_counts = NULL;
    descr->estimated = 0;
    descr->c_nnz = 0;

    if (descr->algo == RVSP_SPGEMM_ALGO_HASH || descr->algo == RVSP_SPGEMM_ALGO_HEAP) {
        int32_t max_row = 0;
        status = rvsp_merge_symbolic(A, B, &descr->c_row_ptr,
            &descr->c_col_idx, &descr->op_counts, &max_row);
        if (status != RVSP_SUCCESS)
            return status;
        if (descr->algo == RVSP_SPGEMM_ALGO_HASH) {
            descr->sparse_capacity = rvsp_hash_capacity(max_row);
            descr->workspace_bytes = descr->sparse_capacity * (sizeof(int32_t) + sizeof(float));
        } else {
            int32_t max_fan = 0;
            for (int32_t r = 0; r < A->rows; ++r)
                if (A->row_ptr[r + 1] - A->row_ptr[r] > max_fan)
                    max_fan = A->row_ptr[r + 1] - A->row_ptr[r];
            descr->sparse_capacity = (size_t)max_fan;
            descr->workspace_bytes = rvsp_heap_workspace_bytes(max_fan);
        }
        if (!descr->workspace_bytes)
            return RVSP_ERROR_ALLOCATION_FAILED;
        if (descr->workspace_bytes > descr->workspace_limit)
            return RVSP_ERROR_INSUFFICIENT_WORKSPACE;
        descr->c_nnz = descr->c_row_ptr[A->rows];
        goto capture_dimensions;
    }

    if ((size_t)B->cols > (SIZE_MAX - 256) / 5 ||
        (size_t)A->rows + 1 > SIZE_MAX / sizeof(int64_t))
        return RVSP_ERROR_INDEX_OVERFLOW;
    if ((size_t)(B->cols > 0 ? B->cols : 1) * sizeof(float) > descr->workspace_limit)
        return RVSP_ERROR_INSUFFICIENT_WORKSPACE;

    void *count_ws = malloc(rvsp_count_ws_bytes(B->cols));
    int32_t *c_row_ptr =
        (int32_t *)calloc((size_t)A->rows + 1, sizeof(int32_t));
    int64_t *op_counts =
        (int64_t *)malloc((size_t)(A->rows > 0 ? A->rows : 1) * sizeof(int64_t));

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

    if (status != RVSP_SUCCESS)
    {
        free(count_ws);
        free(c_row_ptr);
        free(op_counts);
        return status;
    }

    int32_t *c_col_idx = malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int32_t));
    if (!c_col_idx) {
        free(count_ws); free(c_row_ptr); free(op_counts);
        return RVSP_ERROR_ALLOCATION_FAILED;
    }
    /* count's touched array becomes radix-sort scratch after markers are
     * cleared. No second symbolic workspace or numeric-time fill is needed. */
    rvsp_symbolic_fill(A->rows, B->cols, A->row_ptr, A->col_idx,
        B->row_ptr, B->col_idx, ws.mark, ws.touched, c_row_ptr, c_col_idx);
    free(count_ws);

    descr->c_row_ptr = c_row_ptr;
    descr->c_col_idx = c_col_idx;
    descr->op_counts = op_counts;
    descr->c_nnz = (int32_t)total_nnz;
    descr->workspace_bytes = (size_t)(B->cols > 0 ? B->cols : 1) * sizeof(float);

capture_dimensions:
    descr->a_rows = A->rows;
    descr->a_cols = A->cols;
    descr->a_nnz = A->nnz;
    descr->b_rows = B->rows;
    descr->b_cols = B->cols;
    descr->b_nnz = B->nnz;

    descr->estimated = 1;

    *workspace_bytes = descr->workspace_bytes;
    *c_nnz_out = descr->c_nnz;

    return RVSP_SUCCESS;
}

static rvsp_status_t compute_impl(rvsp_spgemm_descr_t descr,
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

    if (C == A || C == B)
        return RVSP_ERROR_INVALID_ARGUMENT;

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

    if (C->row_ptr == NULL ||
        (descr->c_nnz > 0 && (C->col_idx == NULL || C->values == NULL)))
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

    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->algo);
    if (!rvsp_spgemm_kernel_available(descr->algo))
    {
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    }

    if (entry->sparse_numeric) {
        memcpy(C->row_ptr, descr->c_row_ptr,
               ((size_t)descr->a_rows + 1) * sizeof(int32_t));
        if (descr->c_nnz > 0)
            memcpy(C->col_idx, descr->c_col_idx, (size_t)descr->c_nnz * sizeof(int32_t));
        entry->sparse_numeric(A, B, C, workspace, descr->sparse_capacity);
        C->nnz = descr->c_nnz;
        C->format = RVSP_FORMAT_CSR;
        return RVSP_SUCCESS;
    }
    const rvsp_numeric_fn numeric = numeric_for(descr->algo);

    memcpy(C->row_ptr, descr->c_row_ptr,
           ((size_t)descr->a_rows + 1) * sizeof(int32_t));
    if (descr->c_nnz > 0)
        memcpy(C->col_idx, descr->c_col_idx, (size_t)descr->c_nnz * sizeof(int32_t));

    float *acc = workspace;
    /* Initialize only the union of touched columns for hypersparse outputs.
     * The preserved numeric drivers drain and clear these columns per row. */
    if (descr->c_nnz < descr->b_cols) {
        for (int32_t p = 0; p < descr->c_nnz; ++p)
            acc[descr->c_col_idx[p]] = 0.0f;
    } else {
        memset(acc, 0, (size_t)descr->b_cols * sizeof(float));
    }

    numeric(descr->a_rows,
            A->row_ptr, A->col_idx, (const float *)A->values,
            B->row_ptr, B->col_idx, (const float *)B->values,
            acc,
            descr->c_row_ptr, C->col_idx, (float *)C->values);

    C->nnz = descr->c_nnz;
    C->format = RVSP_FORMAT_CSR;

    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_spgemm_compute_checked(rvsp_spgemm_descr_t descr,
    const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
    rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes)
{
    if (!descr || !C || !workspace) return RVSP_ERROR_NULL_POINTER;
    if (!descr->estimated) return RVSP_ERROR_INVALID_ARGUMENT;
    if (workspace_bytes < descr->workspace_bytes)
        return RVSP_ERROR_INSUFFICIENT_WORKSPACE;
    if ((uintptr_t)workspace % _Alignof(float))
        return RVSP_ERROR_INVALID_ARGUMENT;
    return compute_impl(descr, A, B, C, workspace);
}

rvsp_status_t rvsp_spgemm_compute(rvsp_spgemm_descr_t descr,
    const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
    rvsp_csr_matrix_t *C, void *workspace)
{
    /* Original API cannot discover caller allocation size. */
    return rvsp_spgemm_compute_checked(descr, A, B, C, workspace, SIZE_MAX);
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
