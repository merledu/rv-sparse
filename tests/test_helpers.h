/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_TEST_HELPERS_H
#define RVSP_TEST_HELPERS_H
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); exit(1); \
} } while (0)
#define OK(expr) CHECK((expr) == RVSP_SUCCESS)
static inline int near_f32(float a, float b)
{
    return isfinite(a) && isfinite(b) && fabsf(a - b) <= 1e-5f + 2e-4f * fabsf(b);
}
#endif
