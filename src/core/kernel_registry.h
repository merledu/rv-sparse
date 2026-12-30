/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_KERNEL_REGISTRY_H
#define RVSP_KERNEL_REGISTRY_H
#include "rv_sparse.h"
#include "../kernels/spgemm/rvsp_spgemm.h"

#include "config.h"

typedef void (*rvsp_numeric_fn)(RVSP_NUMERIC_PARAMS);
typedef void (*rvsp_sparse_numeric_fn)(const rvsp_csr_matrix_t *,
    const rvsp_csr_matrix_t *, rvsp_csr_matrix_t *, void *, size_t);
typedef rvsp_status_t (*rvsp_sparse_workspace_fn)(const rvsp_csr_matrix_t *,
    const rvsp_csr_matrix_t *, const int32_t *, int32_t, size_t *, size_t *);
typedef struct {
    rvsp_kernel_info_t info;
    rvsp_numeric_fn numeric;
    rvsp_sparse_numeric_fn sparse_numeric;
    rvsp_sparse_workspace_fn sparse_workspace;
} rvsp_kernel_entry_t;

rvsp_status_t rvsp_hash_workspace(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    const int32_t *, int32_t, size_t *, size_t *);
rvsp_status_t rvsp_heap_workspace(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    const int32_t *, int32_t, size_t *, size_t *);
rvsp_status_t rvsp_row_auto_workspace(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    const int32_t *, int32_t, size_t *, size_t *);

rvsp_status_t rvsp_merge_symbolic(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, int32_t **rows_out, int32_t **cols_out,
    int64_t **ops_out, int32_t *max_row_out);
size_t rvsp_hash_capacity(int32_t max_row);
void rvsp_hash_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity);
void rvsp_hash_numeric_f64(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity);
void rvsp_hash_mix_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity);
size_t rvsp_heap_workspace_bytes(int32_t max_fan);
void rvsp_heap_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity);
size_t rvsp_row_auto_workspace_bytes(const rvsp_csr_matrix_t *A, const int32_t *c_row_ptr);
void rvsp_row_auto_numeric_f32(const rvsp_csr_matrix_t *A,
    const rvsp_csr_matrix_t *B, rvsp_csr_matrix_t *C, void *workspace, size_t capacity);

const rvsp_kernel_entry_t *rvsp_kernel_find(rvsp_spgemm_algo_t algo);
rvsp_status_t rvsp_window_workspace(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    const int32_t *, int32_t, size_t *, size_t *);
void rvsp_window_numeric_f32(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    rvsp_csr_matrix_t *, void *, size_t);
void rvsp_window_rvv_numeric_f32(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    rvsp_csr_matrix_t *, void *, size_t);
void rvsp_window_asm_numeric_f32(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    rvsp_csr_matrix_t *, void *, size_t);
rvsp_status_t rvsp_span_heap_workspace(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    const int32_t *, int32_t, size_t *, size_t *);
void rvsp_span_heap_numeric_f32(const rvsp_csr_matrix_t *, const rvsp_csr_matrix_t *,
    rvsp_csr_matrix_t *, void *, size_t);
#endif
