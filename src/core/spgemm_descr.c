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
#include "alloc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    size_t offset, capacity;
} rvsp_partition_scratch_t;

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
    rvsp_partition_scratch_t *scratch;
    int requested_threads, workers;
    int32_t *partitions;
    const int32_t *bound_row_ptr, *bound_col_idx;
    int output_bound;
};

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
    d->requested_threads = d->workers = 1;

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
    free(descr->partitions);
    free(descr->scratch);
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

rvsp_status_t rvsp_spgemm_set_threads(rvsp_spgemm_descr_t d, int threads)
{
    if (!d) return RVSP_ERROR_NULL_POINTER;
    if (d->estimated || threads < 1 || threads > 1024) return RVSP_ERROR_INVALID_ARGUMENT;
#ifndef _OPENMP
    if (threads > 1) return RVSP_ERROR_UNSUPPORTED_BACKEND;
#endif
    d->requested_threads = threads;
    return RVSP_SUCCESS;
}

/* Compatibility hook: every compute now copies the retained structure, so
 * replaced/recycled output buffers need no address-based lifetime tracking. */
void rvsp_spgemm_invalidate_structure(rvsp_spgemm_descr_t descr)
{
    if (descr) {
        descr->output_bound = 0;
        descr->bound_row_ptr = descr->bound_col_idx = NULL;
    }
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
    } else if (dense > d->workspace_limit / (size_t)d->workers ||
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

/* Size the existing executors independently for each immutable row partition.
 * Offsets belong to partitions, not runtime thread IDs: a smaller OpenMP team
 * must execute each assigned partition with its own capacity and region. */
static rvsp_status_t plan_workspace(rvsp_spgemm_descr_t d,
    const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b,
    const rvsp_kernel_entry_t *entry)
{
    size_t total = 0;
    for (int t = 0; t < d->workers; ++t) {
        int32_t begin = d->partitions[t], end = d->partitions[t + 1];
        d->scratch[t] = (rvsp_partition_scratch_t){total, 0};
        if (d->c_row_ptr[begin] == d->c_row_ptr[end]) continue;
        size_t bytes = 0, capacity = 0;
        if (entry->sparse_numeric) {
            if (!entry->sparse_workspace) return RVSP_ERROR_UNSUPPORTED_BACKEND;
            int32_t max_row = 0;
            for (int32_t r = begin; r < end; ++r) {
                int32_t n = d->c_row_ptr[r + 1] - d->c_row_ptr[r];
                if (n > max_row) max_row = n;
            }
            rvsp_csr_matrix_t ar = *a;
            ar.rows = end - begin; ar.row_ptr += begin;
            rvsp_status_t status = entry->sparse_workspace(&ar, b,
                d->c_row_ptr + begin, max_row, &bytes, &capacity);
            if (status != RVSP_SUCCESS) return status;
        } else {
            bytes = (size_t)b->cols * sizeof(float);
        }
        if (!bytes || bytes > (size_t)PTRDIFF_MAX) return RVSP_ERROR_INDEX_OVERFLOW;
        if (d->workers > 1) {
            if (bytes > (size_t)PTRDIFF_MAX - 63) return RVSP_ERROR_INDEX_OVERFLOW;
            bytes = RVSP_ALIGN_UP(bytes, 64);
        }
        if (bytes > (size_t)PTRDIFF_MAX - total) return RVSP_ERROR_INDEX_OVERFLOW;
        d->scratch[t].capacity = capacity;
        total += bytes;
    }
    /* Keep the established non-NULL scratch contract for an empty product. */
    d->workspace_bytes = total ? total :
        (a->dtype == RVSP_DTYPE_FP64 ? sizeof(double) : sizeof(float));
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

    if (A->dtype != B->dtype || (descr->algo != RVSP_SPGEMM_ALGO_AUTO &&
        rvsp_kernel_find(descr->algo)->info.dtype != A->dtype))
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    descr->workers = A->rows > 0 && A->rows < descr->requested_threads
        ? A->rows : descr->requested_threads;
    if (A->rows == 0) descr->workers = 1;
    inspect_work(descr, A, B);

    /* Re-estimating discards any structure from a previous call. */
    free(descr->c_row_ptr);
    free(descr->c_col_idx);
    free(descr->op_counts);
    descr->c_row_ptr = NULL;
    descr->c_col_idx = NULL;
    descr->op_counts = NULL;
    descr->estimated = 0;
    descr->c_nnz = 0;
    free(descr->partitions); descr->partitions = NULL;
    free(descr->scratch); descr->scratch = NULL;
    rvsp_spgemm_invalidate_structure(descr);

    /* No structural products means C is empty, regardless of column extent.
     * Do not allocate or initialize a dense marker/accumulator for this case. */
    if (descr->stats.intermediate_products == 0) {
        if ((size_t)A->rows + 1 > SIZE_MAX / sizeof(int64_t))
            return RVSP_ERROR_INDEX_OVERFLOW;
        descr->c_row_ptr = calloc((size_t)A->rows + 1, sizeof(int32_t));
        descr->c_col_idx = malloc(sizeof(int32_t));
        descr->op_counts = calloc((size_t)A->rows + 1, sizeof(int64_t));
        if (!descr->c_row_ptr || !descr->c_col_idx || !descr->op_counts)
            return RVSP_ERROR_ALLOCATION_FAILED;
        goto capture_dimensions;
    }

    if (rvsp_kernel_find(descr->selected_algo)->sparse_numeric) {
        int32_t max_row = 0;
        status = rvsp_merge_symbolic(A, B, &descr->c_row_ptr,
            &descr->c_col_idx, &descr->op_counts, &max_row);
        if (status != RVSP_SUCCESS)
            return status;
        descr->c_nnz = descr->c_row_ptr[A->rows];
        goto capture_dimensions;
    }

    if ((size_t)B->cols > (SIZE_MAX - 256) / 5 ||
        (size_t)A->rows + 1 > SIZE_MAX / sizeof(int64_t))
        return RVSP_ERROR_INDEX_OVERFLOW;
    if ((size_t)B->cols * sizeof(float) > descr->workspace_limit)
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

    int32_t *c_col_idx = rvsp_alloc_array((size_t)total_nnz, sizeof(int32_t));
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

capture_dimensions:
    /* Work-based contiguous row cuts, including one unit per row so empty
     * rows are distributed too. No multiplication of total work by threads. */
    descr->partitions = malloc(((size_t)descr->workers + 1) * sizeof(int32_t));
    descr->scratch = malloc((size_t)descr->workers * sizeof(*descr->scratch));
    if (!descr->partitions || !descr->scratch) return RVSP_ERROR_ALLOCATION_FAILED;
    int64_t total_work = descr->stats.intermediate_products + A->rows, running = 0;
    int32_t next_row = 0;
    descr->partitions[0] = 0;
    for (int t = 1; t < descr->workers; ++t) {
        int64_t target = (total_work / descr->workers) * t +
            ((total_work % descr->workers) * t) / descr->workers;
        while (next_row < A->rows && running < target) {
            running += descr->op_counts[next_row] + 1; ++next_row;
        }
        descr->partitions[t] = next_row;
    }
    descr->partitions[descr->workers] = A->rows;
    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->selected_algo);
    status = plan_workspace(descr, A, B, entry);
    if (status != RVSP_SUCCESS) return status;
    if (entry->sparse_numeric && A->dtype == RVSP_DTYPE_FP32 &&
        descr->algo == RVSP_SPGEMM_ALGO_AUTO && descr->workspace_bytes > descr->workspace_limit) {
        descr->selected_algo = RVSP_SPGEMM_ALGO_HEAP;
        descr->reason = "Hash exceeds numeric budget; use bounded fan-in heap";
        status = plan_workspace(descr, A, B, rvsp_kernel_find(descr->selected_algo));
        if (status != RVSP_SUCCESS) return status;
    }
    if (descr->workspace_bytes > descr->workspace_limit)
        return RVSP_ERROR_INSUFFICIENT_WORKSPACE;
    descr->stats.planned_threads = descr->workers;
    descr->stats.last_threads_used = 0;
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
        (size_t)A->rows * sizeof(int64_t) + (size_t)descr->c_nnz * sizeof(int32_t) +
        ((size_t)descr->workers + 1) * sizeof(int32_t) +
        (size_t)descr->workers * sizeof(*descr->scratch);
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

static void execute_rows(const rvsp_kernel_entry_t *entry,
    const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b, rvsp_csr_matrix_t *c,
    void *workspace, size_t capacity, int32_t begin, int32_t end)
{
    if (begin == end || c->row_ptr[begin] == c->row_ptr[end]) return;
    if (entry->sparse_numeric) {
        rvsp_csr_matrix_t ar = *a, cr = *c;
        ar.rows = cr.rows = end - begin; ar.row_ptr += begin; cr.row_ptr += begin;
        entry->sparse_numeric(&ar, b, &cr, workspace, capacity);
        return;
    }
    float *acc = workspace;
    int32_t first = c->row_ptr[begin], stop = c->row_ptr[end];
    if (stop - first < b->cols) {
        for (int32_t p = first; p < stop; ++p) acc[c->col_idx[p]] = 0.0f;
    } else memset(acc, 0, (size_t)b->cols * sizeof(float));
    entry->numeric(end - begin, a->row_ptr + begin, a->col_idx, a->values,
        b->row_ptr, b->col_idx, b->values, acc, c->row_ptr + begin, c->col_idx, c->values);
}

static rvsp_status_t check_output(rvsp_spgemm_descr_t d, const rvsp_csr_matrix_t *c)
{
    if (!c || !c->row_ptr || (d->c_nnz && (!c->col_idx || !c->values)))
        return RVSP_ERROR_NULL_POINTER;
    if (c->dtype != d->dtype) return RVSP_ERROR_UNSUPPORTED_DTYPE;
    if (c->rows != d->a_rows || c->cols != d->b_cols || c->nnz < d->c_nnz)
        return RVSP_ERROR_INVALID_ARGUMENT;
    return RVSP_SUCCESS;
}

static void copy_structure(rvsp_spgemm_descr_t d, rvsp_csr_matrix_t *c)
{
    memcpy(c->row_ptr, d->c_row_ptr, ((size_t)d->a_rows + 1) * sizeof(int32_t));
    if (d->c_nnz) memcpy(c->col_idx, d->c_col_idx, (size_t)d->c_nnz * sizeof(int32_t));
    c->nnz = d->c_nnz; c->format = RVSP_FORMAT_CSR;
}

rvsp_status_t rvsp_spgemm_bind_output(rvsp_spgemm_descr_t d, rvsp_csr_matrix_t *c)
{
    if (!d || !c) return RVSP_ERROR_NULL_POINTER;
    if (!d->estimated) return RVSP_ERROR_INVALID_ARGUMENT;
    rvsp_status_t status = check_output(d, c);
    if (status != RVSP_SUCCESS) return status;
    copy_structure(d, c);
    d->bound_row_ptr = c->row_ptr; d->bound_col_idx = c->col_idx; d->output_bound = 1;
    return RVSP_SUCCESS;
}

static rvsp_status_t compute_impl(rvsp_spgemm_descr_t descr,
                                  const rvsp_csr_matrix_t *A,
                                  const rvsp_csr_matrix_t *B,
                                  rvsp_csr_matrix_t *C,
                                  void *workspace, int refresh_structure)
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

    if (A->dtype != descr->dtype || B->dtype != descr->dtype)
    {
        return RVSP_ERROR_UNSUPPORTED_DTYPE;
    }

    status = check_output(descr, C);
    if (status != RVSP_SUCCESS) return status;

    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(descr->selected_algo);
    if (!rvsp_spgemm_kernel_available(descr->selected_algo))
    {
        return RVSP_ERROR_UNSUPPORTED_BACKEND;
    }

    if (refresh_structure) copy_structure(descr, C);

    int unavailable = 0;
#ifdef _OPENMP
    if (descr->workers > 1) {
#pragma omp parallel num_threads(descr->workers) shared(unavailable)
        {
            int tid = omp_get_thread_num(), actual = omp_get_num_threads();
            int local_unavailable = entry->info.requires_rvv && !rvsp_rvv_available();
#pragma omp atomic update
            unavailable |= local_unavailable;
#pragma omp barrier
#pragma omp single
            { descr->stats.last_threads_used = actual; }
            /* Assign whole planned partitions if the runtime supplies fewer
             * workers. Each retains its own scratch size and offset. */
            int first = (int)((int64_t)tid * descr->workers / actual);
            int last = (int)((int64_t)(tid + 1) * descr->workers / actual);
            if (!unavailable)
                for (int t = first; t < last; ++t)
                    execute_rows(entry, A, B, C,
                        (unsigned char *)workspace + descr->scratch[t].offset,
                        descr->scratch[t].capacity, descr->partitions[t], descr->partitions[t + 1]);
        }
    } else
#endif
    {
        descr->stats.last_threads_used = 1;
        execute_rows(entry, A, B, C, workspace, descr->scratch[0].capacity, 0, A->rows);
    }
    if (unavailable) return RVSP_ERROR_UNSUPPORTED_BACKEND;

    C->nnz = descr->c_nnz;
    C->format = RVSP_FORMAT_CSR;

    return RVSP_SUCCESS;
}

static rvsp_status_t check_scratch(rvsp_spgemm_descr_t descr,
    rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes)
{
    if (!descr || !C || !workspace) return RVSP_ERROR_NULL_POINTER;
    if (!descr->estimated) return RVSP_ERROR_INVALID_ARGUMENT;
    if (workspace_bytes < descr->workspace_bytes)
        return RVSP_ERROR_INSUFFICIENT_WORKSPACE;
    if ((uintptr_t)workspace % (descr->dtype == RVSP_DTYPE_FP64 ? _Alignof(double) : _Alignof(float)))
        return RVSP_ERROR_INVALID_ARGUMENT;
    return RVSP_SUCCESS;
}

rvsp_status_t rvsp_spgemm_compute_checked(rvsp_spgemm_descr_t descr,
    const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
    rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes)
{
    rvsp_status_t status = check_scratch(descr, C, workspace, workspace_bytes);
    return status == RVSP_SUCCESS ? compute_impl(descr, A, B, C, workspace, 1) : status;
}

rvsp_status_t rvsp_spgemm_compute_values_checked(rvsp_spgemm_descr_t descr,
    const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
    rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes)
{
    rvsp_status_t status = check_scratch(descr, C, workspace, workspace_bytes);
    if (status != RVSP_SUCCESS) return status;
    if (!descr->output_bound || descr->bound_row_ptr != C->row_ptr ||
        descr->bound_col_idx != C->col_idx) return RVSP_ERROR_INVALID_ARGUMENT;
    return compute_impl(descr, A, B, C, workspace, 0);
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
