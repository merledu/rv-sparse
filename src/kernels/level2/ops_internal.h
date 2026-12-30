/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_OPS_INTERNAL_H
#define RVSP_OPS_INTERNAL_H
#include "rv_sparse_ops.h"
void rvsp_spmv_scalar_f32(const rvsp_csr_matrix_t *, const float *, float *);
void rvsp_spmv_scalar_f64(const rvsp_csr_matrix_t *, const double *, double *);
void rvsp_spmm_scalar_f32(const rvsp_csr_matrix_t *, const float *, size_t, int32_t, float *, size_t);
void rvsp_spmm_scalar_f64(const rvsp_csr_matrix_t *, const double *, size_t, int32_t, double *, size_t);
void rvsp_spmv_rvv_f32(const rvsp_csr_matrix_t *, const float *, float *);
void rvsp_spmv_rvv_f64(const rvsp_csr_matrix_t *, const double *, double *);
void rvsp_spmm_rvv_f32(const rvsp_csr_matrix_t *, const float *, size_t, int32_t, float *, size_t);
void rvsp_spmm_rvv_f64(const rvsp_csr_matrix_t *, const double *, size_t, int32_t, double *, size_t);
#endif
