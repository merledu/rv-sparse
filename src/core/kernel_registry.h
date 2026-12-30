/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_KERNEL_REGISTRY_H
#define RVSP_KERNEL_REGISTRY_H
#include "rv_sparse.h"
#include "../kernels/spgemm/rvsp_spgemm.h"

#ifndef RVSP_HAVE_RVV
#if defined(__riscv_vector)
#define RVSP_HAVE_RVV 1
#else
#define RVSP_HAVE_RVV 0
#endif
#endif

typedef void (*rvsp_numeric_fn)(RVSP_NUMERIC_PARAMS);
typedef struct {
    rvsp_kernel_info_t info;
    rvsp_numeric_fn numeric;
} rvsp_kernel_entry_t;

const rvsp_kernel_entry_t *rvsp_kernel_find(rvsp_spgemm_algo_t algo);
#endif
