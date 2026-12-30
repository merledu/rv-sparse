/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#define _DEFAULT_SOURCE
#include "rv_sparse.h"
#include "test_helpers.h"
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
int main(void)
{
    int32_t rp[] = {0, 2, 3, 5}, ci[] = {0, 2, 1, 0, 2};
    float original[] = {1, 2, 3, 4, 5}, av[5];
    rvsp_csr_matrix_t b = {3, 3, 5, rp, ci, original, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t reference; OK(rvsp_spgemm_csr(&b, &b, &reference, NULL));
    rvsp_hardware_info_t hw; OK(rvsp_get_hardware_info(&hw));
    for (size_t k = 0; k < rvsp_spgemm_kernel_count(); ++k) {
        const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(k);
        if (info->dtype != RVSP_DTYPE_FP32 || !rvsp_spgemm_kernel_available(info->algorithm)) continue;
        rvsp_csr_matrix_t a = b; a.values = av;
        for (int p = 0; p < 5; ++p) av[p] = original[p];
        rvsp_spgemm_descr_t d; OK(rvsp_spgemm_descr_create(&d));
        CHECK(rvsp_spgemm_bind_output(d, &reference) == RVSP_ERROR_INVALID_ARGUMENT);
        OK(rvsp_spgemm_set_algo(d, info->algorithm));
        if (hw.openmp) OK(rvsp_spgemm_set_threads(d, 3));
        size_t bytes; int32_t nnz;
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
        int32_t *crp, *cci;
#ifdef __linux__
        long page_size = sysconf(_SC_PAGESIZE); CHECK(page_size > 0);
        size_t page = (size_t)page_size;
        void *indices = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(indices != MAP_FAILED && ((size_t)nnz + 1) * sizeof(int32_t) <= page);
        crp = indices; cci = (int32_t *)((char *)indices + page);
#else
        crp = malloc(4 * sizeof(int32_t)); cci = malloc(((size_t)nnz + 1) * sizeof(int32_t));
#endif
        float *cv = malloc(((size_t)nnz + 1) * sizeof(float)); void *ws = malloc(bytes);
        CHECK(crp && cci && cv && ws);
        rvsp_csr_matrix_t c = {3, 3, nnz, crp, cci, cv, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        CHECK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        OK(rvsp_spgemm_bind_output(d, &c));
#ifdef __linux__
        CHECK(mprotect(indices, 2 * page, PROT_READ) == 0);
#endif
        float factor = 1;
        for (int repeat = 0; repeat < 3; ++repeat) {
            OK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes));
            for (int p = 0; p < nnz; ++p) CHECK(near_f32(cv[p], factor * ((float *)reference.values)[p]));
            for (int p = 0; p < 5; ++p) av[p] *= 2;
            factor *= 2;
        }
#ifdef __linux__
        CHECK(mprotect(indices, 2 * page, PROT_READ | PROT_WRITE) == 0);
#endif
        int32_t other[1]; rvsp_csr_matrix_t replaced = c; replaced.col_idx = other;
        CHECK(rvsp_spgemm_compute_values_checked(d, &a, &b, &replaced, ws, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        rvsp_spgemm_invalidate_structure(d);
        CHECK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        OK(rvsp_spgemm_compute_checked(d, &a, &b, &c, ws, bytes));
        OK(rvsp_spgemm_bind_output(d, &c));
        OK(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
        CHECK(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, ws, bytes) == RVSP_ERROR_INVALID_ARGUMENT);
        free(cv); free(ws); rvsp_spgemm_descr_destroy(d);
#ifdef __linux__
        CHECK(munmap(indices, 2 * page) == 0);
#else
        free(crp); free(cci);
#endif
    }
    rvsp_csr_destroy(&reference); puts("Bound values-only execution, read-only indices and invalidation: PASS"); return 0;
}
