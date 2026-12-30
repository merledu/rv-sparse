/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RV_SPARSE_OPS_H
#define RV_SPARSE_OPS_H
#include "rv_sparse_formats.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Operation-scoped immutable identities; new SpMM variants append IDs. */
typedef enum { RVSP_SPMM_ALGO_ROWPAIR_F32 = 1 } rvsp_spmm_algo_t;
typedef struct {
    rvsp_spmm_algo_t algorithm;
    const char *name, *isa;
    rvsp_dtype_t dtype;
    const char *executor;
} rvsp_spmm_kernel_info_t;
size_t rvsp_spmm_kernel_count(void);
const rvsp_spmm_kernel_info_t *rvsp_spmm_kernel_info(size_t index);
int rvsp_spmm_kernel_available(rvsp_spmm_algo_t algorithm);
/* y = A*x. FP32/FP64 inferred from A; x and y must not overlap. */
rvsp_status_t rvsp_spmv_csr(const rvsp_csr_matrix_t *A, const void *x, void *y,
                           rvsp_backend_t backend);
/* C = A*B, row-major dense matrices, strides in elements; padding untouched. */
rvsp_status_t rvsp_spmm_csr(const rvsp_csr_matrix_t *A, const void *B, size_t ldb,
                           int32_t nrhs, void *C, size_t ldc, rvsp_backend_t backend);
/* Independent FP32 experiment: adjacent equal-pattern rows share RHS vector
 * loads. SCALAR delegates to the preserved scalar SpMM; AUTO permits fallback.
 * The input/output and stride contracts match rvsp_spmm_csr. */
rvsp_status_t rvsp_spmm_csr_rowpair_f32(const rvsp_csr_matrix_t *A, const float *B,
    size_t ldb, int32_t nrhs, float *C, size_t ldc, rvsp_backend_t backend);
rvsp_status_t rvsp_spmv_bsr_f32(const rvsp_bsr_matrix_t *A, const float *x, float *y);
rvsp_status_t rvsp_spmv_sell_f32(const rvsp_sell_matrix_t *A, const float *x, float *y);
/* ELL is accepted by rvsp_spmv_sell_f32. */
#ifdef __cplusplus
}
#endif
#endif
