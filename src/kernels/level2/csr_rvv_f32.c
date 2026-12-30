/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#define RVSP_VALUE float
#define RVSP_MV_FN rvsp_spmv_rvv_f32
#define RVSP_MM_FN rvsp_spmm_rvv_f32
#define RVSP_VEC f32m2
#define RVSP_VEC_T vfloat32m2_t
#define RVSP_RED f32m1
#define RVSP_RED_T vfloat32m1_t
#define RVSP_EXTRACT f32m1_f32
#define RVSP_REDUCTION f32m2_f32m1
#define RVSP_IDX u32m2
#define RVSP_IDX_T vuint32m2_t
#define RVSP_WIDE u64m4
#define RVSP_WIDE_T vuint64m4_t
#define RVSP_SET_VL __riscv_vsetvl_e32m2
#define RVSP_LOAD vle32_v
#define RVSP_STORE vse32_v
#define RVSP_SHIFT 2
#include "csr_rvv.inc"
