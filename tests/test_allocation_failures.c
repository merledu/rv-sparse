/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_formats.h"
#include "test_helpers.h"
#ifdef RVSP_TEST_ALLOC_WRAP
void *__real_malloc(size_t);
void *__real_calloc(size_t, size_t);
void *__real_realloc(void *, size_t);
static int enabled;
static size_t fail_at, calls;
static int failing(void) { return enabled && calls++ == fail_at; }
void *__wrap_malloc(size_t n) { return failing() ? NULL : __real_malloc(n); }
void *__wrap_calloc(size_t n, size_t s) { return failing() ? NULL : __real_calloc(n, s); }
void *__wrap_realloc(void *p, size_t n) { return failing() ? NULL : __real_realloc(p, n); }

static void start(size_t n) { fail_at = n; calls = 0; enabled = 1; }
static void plans(const rvsp_csr_matrix_t *a)
{
    for (size_t k = 0; k < rvsp_spgemm_kernel_count(); ++k) {
        const rvsp_kernel_info_t *info = rvsp_spgemm_kernel_info(k);
        if (info->dtype != RVSP_DTYPE_FP32 || !rvsp_spgemm_kernel_available(info->algorithm)) continue;
        int finished = 0;
        for (size_t failure = 0; failure < 64 && !finished; ++failure) {
            rvsp_spgemm_descr_t d = NULL; size_t bytes; int32_t nnz;
            start(failure);
            rvsp_status_t status = rvsp_spgemm_descr_create(&d);
            if (status == RVSP_SUCCESS) status = rvsp_spgemm_set_algo(d, info->algorithm);
            if (status == RVSP_SUCCESS) status = rvsp_spgemm_work_estimation(d, a, a, &bytes, &nnz);
            finished = calls <= failure;
            enabled = 0;
            CHECK(status == (finished ? RVSP_SUCCESS : RVSP_ERROR_ALLOCATION_FAILED));
            rvsp_spgemm_descr_destroy(d);
        }
        CHECK(finished);
    }
}
int main(void)
{
    int32_t rp[] = {0, 2, 3, 5}, ci[] = {0, 2, 1, 0, 2}; float v[] = {1, 2, 3, 4, 5};
    rvsp_csr_matrix_t a = {3, 3, 5, rp, ci, v, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    plans(&a);
    int32_t empty_rp[] = {0, 0, 0, 0};
    rvsp_csr_matrix_t empty = {3, 3, 0, empty_rp, NULL, NULL,
                               RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    plans(&empty);
    for (int kind = 0; kind < 5; ++kind) {
        int finished = 0;
        for (size_t failure = 0; failure < 64 && !finished; ++failure) {
            rvsp_csr_matrix_t c = {0}; rvsp_bsr_matrix_t b = {0};
            rvsp_sell_matrix_t s = {0}; rvsp_csc_matrix_t col = {0};
            rvsp_spgemm_options_t opts = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
            int32_t ri[] = {0, 0, 1, 2, 2};
            start(failure);
            rvsp_status_t status;
            if (kind == 0) status = rvsp_spgemm_csr(&a, &a, &c, &opts);
            else if (kind == 1) status = rvsp_coo_to_csr(3, 3, 5, ri, ci, v, RVSP_DTYPE_FP32, &c);
            else if (kind == 2) status = rvsp_csr_to_bsr(&a, 2, 2, &b);
            else if (kind == 3) status = rvsp_csr_to_sell(&a, 2, 4, &s);
            else status = rvsp_csr_to_csc(&a, &col);
            finished = calls <= failure;
            enabled = 0;
            CHECK(status == (finished ? RVSP_SUCCESS : RVSP_ERROR_ALLOCATION_FAILED));
            rvsp_csr_destroy(&c); rvsp_bsr_destroy(&b); rvsp_sell_destroy(&s); rvsp_csc_destroy(&col);
        }
        CHECK(finished);
    }
    puts("Every library allocation failure point: PASS"); return 0;
}
#else
int main(void) { puts("SKIP: allocation fault injection requires GNU ld --wrap (CMake Linux)"); return 77; }
#endif
