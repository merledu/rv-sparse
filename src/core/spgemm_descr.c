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
    rvsp_spgemm_algo_t selected_algo;
    const char *reason;
    rvsp_spgemm_stats_t stats;
    int estimated;

    /* Structure computed during work_estimation. */
    int32_t *c_row_ptr;
    int32_t *c_col_idx; /* Complete canonical output structure, owned by plan. */
    int32_t c_nnz;
    int64_t *op_counts;

    /* Input dimensions captured at estimation, checked again at compute. */
    int32_t a_rows, a_cols, a_nnz;
    int32_t b_rows, b_cols, b_nnz;
    rvsp_dtype_t dtype;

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
    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->selected_algo);
    if (!entry)
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    *info = &entry->info;
    *reason = descr->reason;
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
    d->selected_algo = d->algo;
    d->reason = "DEFAULT preserves the scalar SPA baseline";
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
    descr->selected_algo = algo;
    descr->reason = algo == RVSP_SPGEMM_ALGO_AUTO ? "AUTO awaits structural analysis"
                                                : "Explicit algorithm selection";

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

    if (M->dtype != RVSP_DTYPE_FP32 && M->dtype != RVSP_DTYPE_FP64)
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

static void inspect_work(rvsp_spgemm_descr_t d,
                        const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B)
{
    memset(&d->stats, 0, sizeof(d->stats));
    rvsp_spgemm_stats_t *s = &d->stats;
    int64_t contiguous = 0;
    for (int32_t r = 0; r < B->rows; ++r) {
        int32_t n = B->row_ptr[r + 1] - B->row_ptr[r];
        if (n > s->max_b_row_nnz) s->max_b_row_nnz = n;
        if (n > 1 && B->col_idx[B->row_ptr[r + 1] - 1] - B->col_idx[B->row_ptr[r]] == n - 1)
            contiguous += n;
    }
    s->contiguous_b_fraction = B->nnz ? (double)contiguous / B->nnz : 0;
    double m2 = 0;
    for (int32_t r = 0; r < A->rows; ++r) {
        int32_t fan = A->row_ptr[r + 1] - A->row_ptr[r];
        if (fan > s->max_a_row_nnz) s->max_a_row_nnz = fan;
        int64_t products = 0;
        for (int32_t p = A->row_ptr[r]; p < A->row_ptr[r + 1]; ++p) {
            int32_t k = A->col_idx[p];
            products += (int64_t)B->row_ptr[k + 1] - B->row_ptr[k];
        }
        s->intermediate_products += products;
        double delta = (double)products - s->mean_products;
        s->mean_products += delta / ((double)r + 1);
        m2 += delta * ((double)products - s->mean_products);
    }
    s->variance_products = A->rows ? m2 / A->rows : 0;
    d->selected_algo = d->algo;
    if (d->algo != RVSP_SPGEMM_ALGO_AUTO) return;
    if (A->dtype == RVSP_DTYPE_FP64) {
        d->selected_algo = RVSP_SPGEMM_ALGO_HASH_F64;
        d->reason = "FP64 AUTO uses the reusable scalar hash executor";
        return;
    }
    const size_t dense = (size_t)(B->cols > 0 ? B->cols : 1) * sizeof(float);
    if (B->cols > 65536 && s->max_a_row_nnz <= 4) {
        d->selected_algo = RVSP_SPGEMM_ALGO_HEAP;
        d->reason = "Wide output and fan-in <= 4 favor bounded heap scratch";
    } else if (dense > d->workspace_limit ||
               (B->cols > 4096 && s->mean_products < (double)B->cols / 16)) {
        d->selected_algo = RVSP_SPGEMM_ALGO_HASH;
        d->reason = "Sparse wide rows or numeric budget favor bounded hash scratch";
    } else if (rvsp_rvv_available() && s->max_b_row_nnz >= 16 &&
               s->contiguous_b_fraction >= 0.6) {
        d->selected_algo = RVSP_SPGEMM_ALGO_VLA_M1;
        d->reason = "RVV available and >=60% of B entries in full contiguous rows";
    } else {
        d->selected_algo = RVSP_SPGEMM_ALGO_DEFAULT;
        d->reason = "Compact workspace or short/fragmented rows retain scalar SPA";
    }
}

rvsp_status_t rvsp_spgemm_get_stats(rvsp_spgemm_descr_t d, rvsp_spgemm_stats_t *stats)
{
    if (!d || !stats) return RVSP_ERROR_NULL_POINTER;
    if (!d->estimated) return RVSP_ERROR_INVALID_ARGUMENT;
    *stats = d->stats;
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

    inspect_work(descr, A, B);
    if (A->dtype != B->dtype ||
        rvsp_kernel_find(descr->selected_algo)->info.dtype != A->dtype)
        return RVSP_ERROR_UNSUPPORTED_DTYPE;

    /* Re-estimating discards any structure from a previous call. */
    free(descr->c_row_ptr);
    free(descr->c_col_idx);
    free(descr->op_counts);
    descr->c_row_ptr = NULL;
    descr->c_col_idx = NULL;
    descr->op_counts = NULL;
    descr->estimated = 0;
    descr->c_nnz = 0;

    if (rvsp_kernel_find(descr->selected_algo)->sparse_numeric) {
        int32_t max_row = 0;
        status = rvsp_merge_symbolic(A, B, &descr->c_row_ptr,
            &descr->c_col_idx, &descr->op_counts, &max_row);
        if (status != RVSP_SUCCESS)
            return status;
        if (descr->selected_algo == RVSP_SPGEMM_ALGO_ROW_AUTO) {
            descr->sparse_capacity = 0;
            descr->workspace_bytes = rvsp_row_auto_workspace_bytes(A, descr->c_row_ptr);
        } else if (descr->selected_algo != RVSP_SPGEMM_ALGO_HEAP) {
            descr->sparse_capacity = rvsp_hash_capacity(max_row);
            size_t element = sizeof(int32_t) + (A->dtype == RVSP_DTYPE_FP64 ? sizeof(double) : sizeof(float));
            if (descr->sparse_capacity > SIZE_MAX / element)
                return RVSP_ERROR_INDEX_OVERFLOW;
            descr->workspace_bytes = descr->sparse_capacity * element;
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
        if (A->dtype == RVSP_DTYPE_FP32 && descr->algo == RVSP_SPGEMM_ALGO_AUTO &&
            descr->workspace_bytes > descr->workspace_limit) {
            descr->selected_algo = RVSP_SPGEMM_ALGO_HEAP;
            descr->reason = "Hash exceeds numeric budget; use bounded fan-in heap";
            descr->sparse_capacity = (size_t)descr->stats.max_a_row_nnz;
            descr->workspace_bytes = rvsp_heap_workspace_bytes(descr->stats.max_a_row_nnz);
        }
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
    descr->stats.output_nnz = descr->c_nnz;
    for (int32_t r = 0; r < A->rows; ++r) {
        int32_t n = descr->c_row_ptr[r + 1] - descr->c_row_ptr[r];
        if (n > descr->stats.max_output_row_nnz) descr->stats.max_output_row_nnz = n;
    }
    descr->stats.output_density = A->rows && B->cols
        ? (double)descr->c_nnz / ((double)A->rows * B->cols) : 0;
    descr->stats.products_per_output = descr->c_nnz
        ? (double)descr->stats.intermediate_products / descr->c_nnz : 0;
    descr->stats.conventional_flops = 2.0 * (double)descr->stats.intermediate_products;
    double value_bytes = A->dtype == RVSP_DTYPE_FP64 ? 8.0 : 4.0;
    descr->stats.spa_logical_bytes = (4.0 + 3.0 * value_bytes) * (double)descr->stats.intermediate_products +
        (12.0 + value_bytes) * A->nnz + (4.0 + value_bytes) * descr->c_nnz + 4.0 * ((double)A->rows + 1);
    descr->stats.spa_arithmetic_intensity = descr->stats.conventional_flops /
        descr->stats.spa_logical_bytes;
    descr->stats.workspace_bytes = descr->workspace_bytes;
    descr->stats.retained_structure_bytes = ((size_t)A->rows + 1) * sizeof(int32_t) +
        (size_t)A->rows * sizeof(int64_t) + (size_t)descr->c_nnz * sizeof(int32_t);
    descr->a_rows = A->rows;
    descr->a_cols = A->cols;
    descr->a_nnz = A->nnz;
    descr->b_rows = B->rows;
    descr->b_cols = B->cols;
    descr->b_nnz = B->nnz;
    descr->dtype = A->dtype;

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

    if (C->dtype != descr->dtype || A->dtype != descr->dtype || B->dtype != descr->dtype)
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

    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->selected_algo);
    if (!rvsp_spgemm_kernel_available(descr->selected_algo))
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
    const rvsp_numeric_fn numeric = numeric_for(descr->selected_algo);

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
    if ((uintptr_t)workspace % (descr->dtype == RVSP_DTYPE_FP64 ? _Alignof(double) : _Alignof(float)))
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
