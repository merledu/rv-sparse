/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "ops_internal.h"
#define RVSP_VALUE float
#define RVSP_MV_FN rvsp_spmv_scalar_f32
#define RVSP_MM_FN rvsp_spmm_scalar_f32
#include "csr_scalar.inc"
