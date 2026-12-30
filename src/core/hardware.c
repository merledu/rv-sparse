/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "kernel_registry.h"
#if defined(__linux__) && defined(__riscv)
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <linux/prctl.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

int rvsp_rvv_available(void)
{
#if RVSP_HAVE_RVV && defined(__linux__) && defined(__riscv)
    /* ELF HWCAP uses alphabetic ISA bits. Do not execute a vector instruction
     * to probe availability, and do not change the caller's vector policy. */
    if (!(getauxval(AT_HWCAP) & (1UL << ('V' - 'A'))))
        return 0;
#ifdef PR_RISCV_V_GET_CONTROL
    int control = prctl(PR_RISCV_V_GET_CONTROL, 0L, 0L, 0L, 0L);
    if (control >= 0 &&
        (control & PR_RISCV_V_VSTATE_CTRL_CUR_MASK) == PR_RISCV_V_VSTATE_CTRL_OFF)
        return 0;
#endif
    return 1;
#elif RVSP_HAVE_RVV && defined(RVSP_ASSUME_RVV)
    /* Explicit opt-in for a bare-metal environment that manages vector state. */
    return 1;
#else
    return 0;
#endif
}

rvsp_status_t rvsp_get_hardware_info(rvsp_hardware_info_t *info)
{
    if (!info)
        return RVSP_ERROR_NULL_POINTER;
    info->rvv_compiled = RVSP_HAVE_RVV;
    info->rvv_usable = rvsp_rvv_available();
#ifdef _OPENMP
    info->openmp = 1;
    info->max_threads = omp_get_max_threads();
#else
    info->openmp = 0;
    info->max_threads = 1;
#endif
    return RVSP_SUCCESS;
}
