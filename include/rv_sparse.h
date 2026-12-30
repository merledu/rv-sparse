/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * This file is part of rv-sparse.
 *
 * Public API for the rv-sparse library.
 */

#ifndef RV_SPARSE_H
#define RV_SPARSE_H

#include <stddef.h>

#include "rv_sparse_types.h"

#ifdef __cplusplus
extern "C"
{
#endif

#define RVSP_VERSION_MAJOR 0
#define RVSP_VERSION_MINOR 2
#define RVSP_VERSION_PATCH 0

    const char *rvsp_get_version(void);

    const char *rvsp_status_to_string(rvsp_status_t status);

    /* Immutable registry, including kernels unavailable on this host. */
    size_t rvsp_spgemm_kernel_count(void);
    const rvsp_kernel_info_t *rvsp_spgemm_kernel_info(size_t index);
    int rvsp_spgemm_kernel_available(rvsp_spgemm_algo_t algo);
    int rvsp_rvv_available(void);
    rvsp_status_t rvsp_get_hardware_info(rvsp_hardware_info_t *info);
    rvsp_status_t rvsp_spgemm_get_selected_kernel(rvsp_spgemm_descr_t descr,
                                                 const rvsp_kernel_info_t **info,
                                                 const char **reason);
    rvsp_status_t rvsp_spgemm_get_stats(rvsp_spgemm_descr_t descr,
                                       rvsp_spgemm_stats_t *stats);

    /*
     * CSR matrix lifecycle.
     *
     * rvsp_csr_create() does not take ownership of user-provided arrays.
     * rvsp_spgemm_csr() may allocate output arrays for C.
     * rvsp_csr_destroy() frees internal arrays only when owns_data is set.
     */
    rvsp_status_t rvsp_csr_create(
        rvsp_csr_matrix_t *A,
        int32_t rows,
        int32_t cols,
        int32_t nnz,
        int32_t *row_ptr,
        int32_t *col_idx,
        void *values,
        rvsp_dtype_t dtype);

    rvsp_status_t rvsp_csr_validate(const rvsp_csr_matrix_t *A);

    /* Also checks strictly ascending, unique columns in each row. */
    rvsp_status_t rvsp_csr_validate_canonical(const rvsp_csr_matrix_t *A);

    void rvsp_csr_destroy(rvsp_csr_matrix_t *A);

    /*
     * Sparse matrix-matrix multiplication:
     *
     *     C = A * B
     *
     * Modern FP32/FP64 CSR executors; scalar and RVV availability depends on
     * precision and build. Legacy scalar INT8 -> INT32 is range checked.
     * Inputs must be canonical; C must be vacant and disjoint from operands.
     */
    rvsp_status_t rvsp_spgemm_csr(
        const rvsp_csr_matrix_t *A,
        const rvsp_csr_matrix_t *B,
        rvsp_csr_matrix_t *C,
        const rvsp_spgemm_options_t *options);

    /*
    * Two phase SpGEMM.
    *
    * Create a descriptor, optionally select an algorithm, perform structure
    * analysis, compute the result, then destroy the descriptor.
    *
    * A descriptor can be reused across compute() calls when the input sparsity
    * pattern is unchanged.
    *
    * A and B must be in canonical CSR form before calling these functions.
    */

    rvsp_status_t rvsp_spgemm_descr_create(rvsp_spgemm_descr_t *descr);

    /*
    * Destroys a descriptor and releases its internal resources.
    *
    * NULL is accepted.
    */
    void rvsp_spgemm_descr_destroy(rvsp_spgemm_descr_t descr);

    /*
    * Selects the algorithm used by the descriptor.
    *
    * Must be called before work_estimation().
    */
    rvsp_status_t rvsp_spgemm_set_algo(rvsp_spgemm_descr_t descr,
                                    rvsp_spgemm_algo_t algo);

    /* Numeric scratch budget. Set before work_estimation; SIZE_MAX is unlimited.
     * Includes partition-local regions and worker padding. Does not limit
     * retained output structure or temporary symbolic memory. */
    rvsp_status_t rvsp_spgemm_set_workspace_limit(rvsp_spgemm_descr_t descr, size_t bytes);
    /* Explicit team size, 1..1024, set before analysis. Default is 1.
     * Builds without OpenMP reject requests greater than one. */
    rvsp_status_t rvsp_spgemm_set_threads(rvsp_spgemm_descr_t descr, int threads);

    /*
    * Analyzes the structure of A and B and determines the structure of C.
    *
    * workspace_bytes reports the workspace required by compute().
    * c_nnz_out reports the exact number of structural nonzeros in C.
    *
    * Calling work_estimation() again replaces the structure stored in the
    * descriptor.
    */
    rvsp_status_t rvsp_spgemm_work_estimation(rvsp_spgemm_descr_t descr,
                                            const rvsp_csr_matrix_t *A,
                                            const rvsp_csr_matrix_t *B,
                                            size_t *workspace_bytes,
                                            int32_t *c_nnz_out);

    /*
    * Computes C = A * B using the structure produced by work_estimation().
    *
    * C must provide storage for its row pointers, column indices and values.
    * workspace must provide at least workspace_bytes bytes.
    *
    * Repeated calls with the same input structure reuse the analyzed structure.
    */
    rvsp_status_t rvsp_spgemm_compute(rvsp_spgemm_descr_t descr,
                                    const rvsp_csr_matrix_t *A,
                                    const rvsp_csr_matrix_t *B,
                                    rvsp_csr_matrix_t *C,
                                    void *workspace);

    /* Preferred sized API. Rejects short or misaligned scratch before writing
     * output. Scratch must be aligned for the result datatype (malloc suffices). */
    rvsp_status_t rvsp_spgemm_compute_checked(rvsp_spgemm_descr_t descr,
        const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
        rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes);

    /* Optional values-only execution for stable output storage. Binding copies
     * the analyzed structure once. Keep row_ptr/col_idx contents and lifetime
     * unchanged until rebind/invalidate/reanalysis; values storage may change.
     * compute_values_checked never writes row_ptr or col_idx, which may be
     * made read-only. It rejects unbound/replaced index buffers. */
    rvsp_status_t rvsp_spgemm_bind_output(rvsp_spgemm_descr_t descr, rvsp_csr_matrix_t *C);
    rvsp_status_t rvsp_spgemm_compute_values_checked(rvsp_spgemm_descr_t descr,
        const rvsp_csr_matrix_t *A, const rvsp_csr_matrix_t *B,
        rvsp_csr_matrix_t *C, void *workspace, size_t workspace_bytes);

    /*
    * Returns the intermediate product count for each output row.
    *
    * The counts are valid until the next call to work_estimation().
    * n must be at least the number of rows analyzed by work_estimation().
    */
    rvsp_status_t rvsp_spgemm_get_op_counts(rvsp_spgemm_descr_t descr,
                                            int64_t *op_counts_out,
                                            int32_t n);

    /*
    * Clears an optional output binding. Ordinary compute() always repopulates
    * indices; compute_values_checked() requires a new bind afterward.
    */
    void rvsp_spgemm_invalidate_structure(rvsp_spgemm_descr_t descr);

#ifdef __cplusplus
}
#endif

#endif /* RV_SPARSE_H */
