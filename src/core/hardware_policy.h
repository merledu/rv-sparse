/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_HARDWARE_POLICY_H
#define RVSP_HARDWARE_POLICY_H
#include <errno.h>
/* Stable Linux UAPI values; use them even with older libc/kernel headers. */
enum { RVSP_LINUX_V_GET_CONTROL = 70, RVSP_LINUX_V_CUR_MASK = 3, RVSP_LINUX_V_OFF = 1 };
static inline int rvsp_linux_vector_policy_allows(int hwcap_v, int control, int error)
{
    if (!hwcap_v) return 0;
    /* Older kernels/emulators without this query have no per-thread V policy.
     * A denied/otherwise failed query is unknown and must fail closed. */
    if (control < 0) return error == EINVAL || error == ENOSYS;
    return (control & RVSP_LINUX_V_CUR_MASK) != RVSP_LINUX_V_OFF;
}
#endif
