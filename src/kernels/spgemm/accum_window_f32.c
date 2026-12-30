/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Local-window experiment. Independent implementation; no imported source. */
#include "../../core/kernel_registry.h"
static inline void window_span(float scale, int32_t begin, int32_t end,
    const int32_t *columns, const float *values, int32_t base, float *acc)
{
    for (int32_t p = begin; p < end; ++p)
        acc[columns[p] - base] += scale * values[p];
}
#define RVSP_WINDOW_NAME rvsp_window_numeric_f32
#include "window_core_f32.inc"
