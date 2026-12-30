/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * rv-sparse is an experimental sparse linear algebra library focused on
 * portable sparse kernels and future RISC-V optimization.
 *
 * This source file implements part of the internal backend infrastructure
 * used by the public API.
 */

#include "rv_sparse.h"
#define RVSP_STRING_(value) #value
#define RVSP_STRING(value) RVSP_STRING_(value)

const char *rvsp_get_version(void)
{
    return RVSP_STRING(RVSP_VERSION_MAJOR) "." RVSP_STRING(RVSP_VERSION_MINOR) "." RVSP_STRING(RVSP_VERSION_PATCH);
}

const char *rvsp_status_to_string(rvsp_status_t status)
{
    switch (status)
    {
    case RVSP_SUCCESS:
        return "success";
    case RVSP_ERROR_NULL_POINTER:
        return "null pointer";
    case RVSP_ERROR_INVALID_ARGUMENT:
        return "invalid argument";
    case RVSP_ERROR_INVALID_CSR:
        return "invalid CSR matrix";
    case RVSP_ERROR_UNSUPPORTED_DTYPE:
        return "unsupported data type";
    case RVSP_ERROR_UNSUPPORTED_BACKEND:
        return "unsupported backend";
    case RVSP_ERROR_ALLOCATION_FAILED:
        return "allocation failed";
    case RVSP_ERROR_INDEX_OVERFLOW:
        return "index capacity exceeded";
    case RVSP_ERROR_INSUFFICIENT_WORKSPACE:
        return "insufficient workspace";
    case RVSP_ERROR_NUMERIC_OVERFLOW:
        return "numeric result out of range";
    default:
        return "unknown error";
    }
}
