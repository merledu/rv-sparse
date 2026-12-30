/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_ROWPAIR_INTERNAL_H
#define RVSP_ROWPAIR_INTERNAL_H
#include "rv_sparse_ops.h"
void rvsp_spmm_rowpair_rvv_f32(const rvsp_csr_matrix_t *, const float *, size_t,
                              int32_t, float *, size_t);
#endif
