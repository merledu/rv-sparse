/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#define RVSP_VALUE double
#define RVSP_MV_FN rvsp_spmv_rvv_f64
#define RVSP_MM_FN rvsp_spmm_rvv_f64
#define RVSP_VEC f64m2
#define RVSP_VEC_T vfloat64m2_t
#define RVSP_RED f64m1
#define RVSP_RED_T vfloat64m1_t
#define RVSP_EXTRACT f64m1_f64
#define RVSP_REDUCTION f64m2_f64m1
#define RVSP_IDX u32m1
#define RVSP_IDX_T vuint32m1_t
#define RVSP_WIDE u64m2
#define RVSP_WIDE_T vuint64m2_t
#define RVSP_SET_VL __riscv_vsetvl_e64m2
#define RVSP_LOAD vle64_v
#define RVSP_STORE vse64_v
#define RVSP_SHIFT 3
#include "csr_rvv.inc"
