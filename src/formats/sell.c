/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse_formats.h"
#include "../core/alloc.h"
typedef struct { int32_t row, nnz; } row_key;
static int compare_row(const void *lhs, const void *rhs)
{
    const row_key *a = lhs, *b = rhs;
    if (a->nnz != b->nnz) return (a->nnz < b->nnz) - (a->nnz > b->nnz);
    return (a->row > b->row) - (a->row < b->row);
}
void rvsp_sell_destroy(rvsp_sell_matrix_t *s)
{
    if (!s) return;
    if (s->owns_data) {
        free(s->slice_ptr); free(s->slice_width); free(s->row_ids);
        free(s->row_nnz); free(s->col_idx); free(s->values);
    }
    memset(s, 0, sizeof(*s));
}
rvsp_status_t rvsp_csr_to_sell(const rvsp_csr_matrix_t *a, int32_t height,
                              int32_t sigma, rvsp_sell_matrix_t *s)
{
    if (!a || !s) return RVSP_ERROR_NULL_POINTER;
    if (height <= 0 || sigma < 0 || (sigma && (sigma < height || sigma % height)))
        return RVSP_ERROR_INVALID_ARGUMENT;
    rvsp_status_t status = rvsp_csr_validate_canonical(a);
    if (status != RVSP_SUCCESS) return status;
    if (a->dtype != RVSP_DTYPE_FP32) return RVSP_ERROR_UNSUPPORTED_DTYPE;
    int32_t ns = a->rows / height + (a->rows % height != 0);
    row_key *order = rvsp_alloc_array((size_t)a->rows, sizeof(*order));
    rvsp_sell_matrix_t out = {a->rows, a->cols, a->nnz, height, sigma, ns,
        rvsp_alloc_array((size_t)ns + 1, sizeof(size_t)),
        rvsp_alloc_array((size_t)ns, sizeof(int32_t)),
        rvsp_alloc_array((size_t)a->rows, sizeof(int32_t)),
        rvsp_alloc_array((size_t)a->rows, sizeof(int32_t)), NULL, NULL, 0, 1};
    if (!order || !out.slice_ptr || !out.slice_width || !out.row_ids || !out.row_nnz) {
        free(order); rvsp_sell_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED;
    }
    for (int32_t r = 0; r < a->rows; ++r)
        order[r] = (row_key){r, a->row_ptr[r + 1] - a->row_ptr[r]};
    if (sigma)
        for (size_t start = 0; start < (size_t)a->rows; start += (size_t)sigma) {
            size_t count = (size_t)a->rows - start;
            if (count > (size_t)sigma) count = (size_t)sigma;
            qsort(order + start, count, sizeof(*order), compare_row);
        }
    for (int32_t r = 0; r < a->rows; ++r) {
        out.row_ids[r] = order[r].row; out.row_nnz[r] = order[r].nnz;
    }
    out.slice_ptr[0] = 0;
    for (int32_t slice = 0; slice < ns; ++slice) {
        size_t base = (size_t)slice * height;
        size_t lanes = (size_t)a->rows - base;
        if (lanes > (size_t)height) lanes = (size_t)height;
        int32_t width = 0;
        for (size_t lane = 0; lane < lanes; ++lane)
            if (order[base + lane].nnz > width) width = order[base + lane].nnz;
        if ((size_t)width > (SIZE_MAX - out.slot_count) / (size_t)height) {
            free(order); rvsp_sell_destroy(&out); return RVSP_ERROR_INDEX_OVERFLOW;
        }
        out.slot_count += (size_t)width * height;
        out.slice_width[slice] = width; out.slice_ptr[slice + 1] = out.slot_count;
    }
    out.col_idx = rvsp_alloc_array(out.slot_count, sizeof(int32_t));
    out.values = rvsp_alloc_array(out.slot_count, sizeof(float));
    if (!out.col_idx || !out.values) {
        free(order); rvsp_sell_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED;
    }
    memset(out.col_idx, 0xff, out.slot_count * sizeof(int32_t));
    memset(out.values, 0, out.slot_count * sizeof(float));
    for (int32_t r = 0; r < a->rows; ++r) {
        int32_t original = order[r].row;
        size_t base = out.slice_ptr[r / height] + (size_t)(r % height);
        for (int32_t j = 0; j < order[r].nnz; ++j) {
            size_t dst = base + (size_t)j * height;
            int32_t src = a->row_ptr[original] + j;
            out.col_idx[dst] = a->col_idx[src]; out.values[dst] = ((float *)a->values)[src];
        }
    }
    free(order); *s = out; return RVSP_SUCCESS;
}
rvsp_status_t rvsp_sell_validate(const rvsp_sell_matrix_t *s)
{
    if (!s || !s->slice_ptr || (s->rows > 0 && (!s->row_ids || !s->row_nnz)) ||
        (s->nslices > 0 && !s->slice_width) || (s->slot_count && (!s->col_idx || !s->values)))
        return RVSP_ERROR_NULL_POINTER;
    if (s->rows < 0 || s->cols < 0 || s->nnz < 0 || s->slice_height <= 0 || s->sigma < 0 ||
        (s->sigma && (s->sigma < s->slice_height || s->sigma % s->slice_height)))
        return RVSP_ERROR_INVALID_ARGUMENT;
    int32_t ns = s->rows / s->slice_height + (s->rows % s->slice_height != 0);
    if (s->nslices != ns || s->slice_ptr[0] != 0 || s->slice_ptr[ns] != s->slot_count)
        return RVSP_ERROR_INVALID_CSR;
    uint8_t *seen = calloc((size_t)s->rows + 1, 1);
    if (!seen) return RVSP_ERROR_ALLOCATION_FAILED;
    rvsp_status_t status = RVSP_ERROR_INVALID_CSR;
    int64_t nnz = 0;
    for (int32_t sl = 0; sl < ns; ++sl) {
        int32_t width = s->slice_width[sl];
        if (width < 0 || s->slice_ptr[sl] > s->slice_ptr[sl + 1] ||
            (size_t)width > (SIZE_MAX - s->slice_ptr[sl]) / (size_t)s->slice_height ||
            s->slice_ptr[sl + 1] != s->slice_ptr[sl] + (size_t)width * s->slice_height) goto done;
    }
    for (int32_t r = 0; r < s->rows; ++r) {
        int32_t original = s->row_ids[r], n = s->row_nnz[r];
        if (original < 0 || original >= s->rows || seen[original] || n < 0 ||
            n > s->slice_width[r / s->slice_height]) goto done;
        seen[original] = 1; nnz += n;
        int32_t prev = -1;
        for (int32_t j = 0; j < n; ++j) {
            size_t p = s->slice_ptr[r / s->slice_height] + (size_t)j * s->slice_height + r % s->slice_height;
            int32_t col = s->col_idx[p];
            if (col < 0 || col >= s->cols || col <= prev) goto done;
            prev = col;
        }
    }
    if (nnz == s->nnz) status = RVSP_SUCCESS;
done:
    free(seen); return status;
}
rvsp_status_t rvsp_sell_to_csr(const rvsp_sell_matrix_t *s, rvsp_csr_matrix_t *c)
{
    if (!c) return RVSP_ERROR_NULL_POINTER;
    rvsp_status_t status = rvsp_sell_validate(s);
    if (status != RVSP_SUCCESS) return status;
    rvsp_csr_matrix_t out = {s->rows, s->cols, s->nnz,
        rvsp_alloc_array((size_t)s->rows + 1, sizeof(int32_t)),
        rvsp_alloc_array((size_t)s->nnz, sizeof(int32_t)), rvsp_alloc_array((size_t)s->nnz, sizeof(float)),
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    if (!out.row_ptr || !out.col_idx || !out.values) { rvsp_csr_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED; }
    out.row_ptr[0] = 0;
    for (int32_t r = 0; r < s->rows; ++r) out.row_ptr[s->row_ids[r] + 1] = s->row_nnz[r];
    for (int32_t r = 0; r < s->rows; ++r) out.row_ptr[r + 1] += out.row_ptr[r];
    for (int32_t r = 0; r < s->rows; ++r)
        for (int32_t j = 0; j < s->row_nnz[r]; ++j) {
            size_t src = s->slice_ptr[r / s->slice_height] + (size_t)j * s->slice_height + r % s->slice_height;
            int32_t dst = out.row_ptr[s->row_ids[r]] + j;
            out.col_idx[dst] = s->col_idx[src]; ((float *)out.values)[dst] = s->values[src];
        }
    *c = out; return RVSP_SUCCESS;
}
rvsp_status_t rvsp_csr_to_ell(const rvsp_csr_matrix_t *a, rvsp_ell_matrix_t *e)
{
    if (!a) return RVSP_ERROR_NULL_POINTER;
    return rvsp_csr_to_sell(a, a->rows > 0 ? a->rows : 1, 0, e);
}
