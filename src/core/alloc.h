/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#ifndef RVSP_ALLOC_H
#define RVSP_ALLOC_H
#include <stdlib.h>
#include "rv_sparse.h"
static inline size_t rvsp_dtype_size(rvsp_dtype_t dtype)
{
    switch (dtype) {
    case RVSP_DTYPE_INT8: return 1;
    case RVSP_DTYPE_BF16: return 2;
    case RVSP_DTYPE_INT32: case RVSP_DTYPE_FP32: return 4;
    case RVSP_DTYPE_FP64: return 8;
    default: return 0;
    }
}
static inline void *rvsp_alloc_array(size_t n, size_t size)
{
    /* Objects larger than PTRDIFF_MAX cannot support defined C pointer
     * differences and are rejected by common allocators/toolchains. */
    const size_t limit = (size_t)PTRDIFF_MAX;
    if (!size || size > limit || n > limit / size) return NULL;
    return malloc((n ? n : 1) * size);
}
#endif
