/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * Public API for the rv-sparse library.
 */

#ifndef RV_SPARSE_TYPES_H
#define RV_SPARSE_TYPES_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        RVSP_SUCCESS = 0,
        RVSP_ERROR_NULL_POINTER = -1,
        RVSP_ERROR_INVALID_ARGUMENT = -2,
        RVSP_ERROR_INVALID_CSR = -3,
        RVSP_ERROR_UNSUPPORTED_DTYPE = -4,
        RVSP_ERROR_UNSUPPORTED_BACKEND = -5,
        RVSP_ERROR_ALLOCATION_FAILED = -6,
        RVSP_ERROR_INDEX_OVERFLOW = -7,
        RVSP_ERROR_INSUFFICIENT_WORKSPACE = -8,
        RVSP_ERROR_NUMERIC_OVERFLOW = -9
    } rvsp_status_t;

    typedef enum
    {
        RVSP_DTYPE_INT8,
        RVSP_DTYPE_INT32,
        RVSP_DTYPE_BF16,
        RVSP_DTYPE_FP32,
        RVSP_DTYPE_FP64
    } rvsp_dtype_t;

    typedef enum
    {
        RVSP_FORMAT_CSR
    } rvsp_format_t;

    typedef enum
    {
        RVSP_BACKEND_SCALAR,
        RVSP_BACKEND_SCALAR_UNROLL4,
        RVSP_BACKEND_RVV_INTRINSICS,
        RVSP_BACKEND_AUTO,
        RVSP_BACKEND_HASH,
        RVSP_BACKEND_HEAP
    } rvsp_backend_t;

    typedef struct
    {
        int32_t rows;
        int32_t cols;
        int32_t nnz;

        int32_t *row_ptr;
        int32_t *col_idx;
        void *values;

        rvsp_dtype_t dtype;
        rvsp_format_t format;

        int owns_data;
    } rvsp_csr_matrix_t;

    typedef struct
    {
        rvsp_backend_t backend;
        rvsp_dtype_t input_dtype;
        rvsp_dtype_t output_dtype;
    } rvsp_spgemm_options_t;

    /*
    * Opaque SpGEMM operation descriptor.
    *
    * Stores the selected algorithm and analyzed output structure between
    * the structure and numeric phases.
    */
    typedef struct rvsp_spgemm_descr *rvsp_spgemm_descr_t;

    /*
    * SpGEMM accumulation strategy.
    *
    * RVSP_SPGEMM_ALGO_DEFAULT uses the scalar implementation.
    * The RVV strategies require a build with the RISC-V Vector extension.
    */
    typedef enum
    {
        RVSP_SPGEMM_ALGO_DEFAULT = 0, /* scalar */
        RVSP_SPGEMM_ALGO_RVV = 1,      /* gather and scatter */
        RVSP_SPGEMM_ALGO_CONTIG = 2,   /* unit stride on contiguous runs */
        RVSP_SPGEMM_ALGO_ADAPTIVE = 3, /* selects between available strategies */
        RVSP_SPGEMM_ALGO_VLA_M1 = 4,
        RVSP_SPGEMM_ALGO_VLA_M2 = 5,
        RVSP_SPGEMM_ALGO_VLA_M4 = 6,
        RVSP_SPGEMM_ALGO_HASH = 7,
        RVSP_SPGEMM_ALGO_HEAP = 8,
        RVSP_SPGEMM_ALGO_AUTO = 9,
        RVSP_SPGEMM_ALGO_HASH_F64 = 10,
        RVSP_SPGEMM_ALGO_ROW_AUTO = 11,
        RVSP_SPGEMM_ALGO_HASH_MIX = 12,
        RVSP_SPGEMM_ALGO_WINDOW = 13,
        RVSP_SPGEMM_ALGO_WINDOW_RVV = 14,
        RVSP_SPGEMM_ALGO_WINDOW_ASM = 15,
        RVSP_SPGEMM_ALGO_SPAN_HEAP = 16
    } rvsp_spgemm_algo_t;

    typedef struct
    {
        rvsp_spgemm_algo_t algorithm;
        const char *name;
        const char *operation;
        rvsp_format_t format;
        rvsp_dtype_t dtype;
        const char *isa;
        const char *accumulator;
        int requires_rvv;
        int supports_threads;
    } rvsp_kernel_info_t;

    typedef struct
    {
        int rvv_compiled;
        int rvv_usable; /* Availability for the calling thread. */
        int openmp;
        int max_threads;
    } rvsp_hardware_info_t;

    typedef struct
    {
        int64_t intermediate_products;
        int32_t output_nnz;
        int32_t max_a_row_nnz, max_b_row_nnz, max_output_row_nnz;
        double mean_products, variance_products;
        double contiguous_b_fraction;
        double output_density, products_per_output;
        double conventional_flops; /* Exactly 2 * intermediate_products. */
        double spa_logical_bytes;  /* Logical traffic model, not measured bytes. */
        double spa_arithmetic_intensity;
        size_t workspace_bytes, retained_structure_bytes;
        int planned_threads, last_threads_used;
    } rvsp_spgemm_stats_t;

#ifdef __cplusplus
}
#endif

#endif /*RV_SPARSE_TYPES_H */
