/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_CONFIG_H
#define RVSP_CONFIG_H
#ifndef RVSP_HAVE_RVV
#if defined(__riscv_vector)
#define RVSP_HAVE_RVV 1
#else
#define RVSP_HAVE_RVV 0
#endif
#endif
#endif
