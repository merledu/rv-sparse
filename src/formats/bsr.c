/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <limits.h>
#include <string.h>
#include "rv_sparse_formats.h"
#include "../core/alloc.h"
static int compare_u64(const void *lhs, const void *rhs)
{
    uint64_t a = *(const uint64_t *)lhs, b = *(const uint64_t *)rhs;
    return (a > b) - (a < b);
}
static int32_t ceil_div(int32_t n, int32_t d) { return n / d + (n % d != 0); }
static int is_present(const rvsp_bsr_matrix_t *a, size_t p)
{
    return !a->present || ((a->present[p / 8] >> (p % 8)) & 1);
}
void rvsp_bsr_destroy(rvsp_bsr_matrix_t *a)
{
    if (!a) return;
    if (a->owns_data) { free(a->row_ptr); free(a->col_idx); free(a->values); free(a->present); }
    memset(a, 0, sizeof(*a));
}
rvsp_status_t rvsp_bsr_validate(const rvsp_bsr_matrix_t *a)
{
    if (!a) return RVSP_ERROR_NULL_POINTER;
    if (a->rows < 0 || a->cols < 0 || a->block_rows <= 0 || a->block_cols <= 0 || a->nnzb < 0)
        return RVSP_ERROR_INVALID_ARGUMENT;
    if ((size_t)a->block_rows > SIZE_MAX / (size_t)a->block_cols)
        return RVSP_ERROR_INDEX_OVERFLOW;
    size_t block = (size_t)a->block_rows * (size_t)a->block_cols;
    if (block > SIZE_MAX / (size_t)(a->nnzb > 0 ? a->nnzb : 1) ||
        block * (size_t)a->nnzb != a->value_count)
        return RVSP_ERROR_INDEX_OVERFLOW;
    rvsp_csr_matrix_t view = {ceil_div(a->rows, a->block_rows), ceil_div(a->cols, a->block_cols),
        a->nnzb, a->row_ptr, a->col_idx, a->values, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    return rvsp_csr_validate_canonical(&view);
}
rvsp_status_t rvsp_csr_to_bsr(const rvsp_csr_matrix_t *a, int32_t br, int32_t bc,
                            rvsp_bsr_matrix_t *b)
{
    if (!a || !b) return RVSP_ERROR_NULL_POINTER;
    if (br <= 0 || bc <= 0) return RVSP_ERROR_INVALID_ARGUMENT;
    if ((size_t)br > SIZE_MAX / (size_t)bc) return RVSP_ERROR_INDEX_OVERFLOW;
    rvsp_status_t status = rvsp_csr_validate_canonical(a);
    if (status != RVSP_SUCCESS) return status;
    if (a->dtype != RVSP_DTYPE_FP32) return RVSP_ERROR_UNSUPPORTED_DTYPE;
    uint64_t *keys = rvsp_alloc_array((size_t)a->nnz, sizeof(*keys));
    if (!keys) return RVSP_ERROR_ALLOCATION_FAILED;
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1]; ++p)
            keys[p] = ((uint64_t)(uint32_t)(r / br) << 32) | (uint32_t)(a->col_idx[p] / bc);
    qsort(keys, (size_t)a->nnz, sizeof(*keys), compare_u64);
    int32_t blocks = 0;
    for (int32_t p = 0; p < a->nnz; ++p)
        if (!p || keys[p] != keys[p - 1]) keys[blocks++] = keys[p];
    const size_t block = (size_t)br * (size_t)bc;
    if (block > SIZE_MAX / (size_t)(blocks > 0 ? blocks : 1) ||
        block * (size_t)blocks > (SIZE_MAX - 7) / sizeof(float)) {
        free(keys); return RVSP_ERROR_INDEX_OVERFLOW;
    }
    size_t count = block * (size_t)blocks, bits = (count + 7) / 8;
    int32_t nrows = ceil_div(a->rows, br);
    rvsp_bsr_matrix_t out = {a->rows, a->cols, br, bc, blocks,
        rvsp_alloc_array((size_t)nrows + 1, sizeof(int32_t)),
        rvsp_alloc_array((size_t)blocks, sizeof(int32_t)),
        rvsp_alloc_array(count, sizeof(float)), rvsp_alloc_array(bits, 1), count, 1};
    if (!out.row_ptr || !out.col_idx || !out.values || !out.present) {
        free(keys); rvsp_bsr_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED;
    }
    memset(out.row_ptr, 0, ((size_t)nrows + 1) * sizeof(int32_t));
    memset(out.values, 0, count * sizeof(float)); memset(out.present, 0, bits);
    for (int32_t p = 0; p < blocks; ++p) {
        ++out.row_ptr[(uint32_t)(keys[p] >> 32) + 1]; out.col_idx[p] = (int32_t)(uint32_t)keys[p];
    }
    for (int32_t r = 0; r < nrows; ++r) out.row_ptr[r + 1] += out.row_ptr[r];
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t p = a->row_ptr[r]; p < a->row_ptr[r + 1]; ++p) {
            int32_t col = a->col_idx[p], target = col / bc;
            int32_t lo = out.row_ptr[r / br], hi = out.row_ptr[r / br + 1];
            while (lo < hi) { int32_t mid = lo + (hi - lo) / 2;
                if (out.col_idx[mid] < target) lo = mid + 1; else hi = mid; }
            size_t dst = (size_t)lo * block + (size_t)(r % br) * bc + col % bc;
            out.values[dst] = ((const float *)a->values)[p];
            out.present[dst / 8] |= (uint8_t)(1u << (dst % 8));
        }
    free(keys); *b = out;
    return RVSP_SUCCESS;
}
rvsp_status_t rvsp_bsr_to_csr(const rvsp_bsr_matrix_t *a, rvsp_csr_matrix_t *c)
{
    if (!c) return RVSP_ERROR_NULL_POINTER;
    rvsp_status_t status = rvsp_bsr_validate(a);
    if (status != RVSP_SUCCESS) return status;
    size_t block = (size_t)a->block_rows * a->block_cols;
    int64_t nnz = 0;
    for (int32_t r = 0; r < a->rows; ++r)
        for (int32_t b = a->row_ptr[r / a->block_rows]; b < a->row_ptr[r / a->block_rows + 1]; ++b)
            for (int32_t j = 0; j < a->block_cols; ++j) {
                int64_t col = (int64_t)a->col_idx[b] * a->block_cols + j;
                size_t p = (size_t)b * block + (size_t)(r % a->block_rows) * a->block_cols + j;
                if (col < a->cols && is_present(a, p)) ++nnz;
            }
    if (nnz > INT32_MAX) return RVSP_ERROR_INDEX_OVERFLOW;
    rvsp_csr_matrix_t out = {a->rows, a->cols, (int32_t)nnz,
        rvsp_alloc_array((size_t)a->rows + 1, sizeof(int32_t)),
        rvsp_alloc_array((size_t)nnz, sizeof(int32_t)), rvsp_alloc_array((size_t)nnz, sizeof(float)),
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    if (!out.row_ptr || !out.col_idx || !out.values) { rvsp_csr_destroy(&out); return RVSP_ERROR_ALLOCATION_FAILED; }
    int32_t dst = 0; out.row_ptr[0] = 0;
    for (int32_t r = 0; r < a->rows; ++r) {
        for (int32_t b = a->row_ptr[r / a->block_rows]; b < a->row_ptr[r / a->block_rows + 1]; ++b)
            for (int32_t j = 0; j < a->block_cols; ++j) {
                int64_t col = (int64_t)a->col_idx[b] * a->block_cols + j;
                size_t p = (size_t)b * block + (size_t)(r % a->block_rows) * a->block_cols + j;
                if (col < a->cols && is_present(a, p)) {
                    out.col_idx[dst] = (int32_t)col; ((float *)out.values)[dst++] = a->values[p];
                }
            }
        out.row_ptr[r + 1] = dst;
    }
    *c = out; return RVSP_SUCCESS;
}
