/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "rv_sparse_ops.h"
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
    int32_t wide_rp[41], wide_ci[79]; float wide_values[79]; int at = 0;
    wide_rp[0] = 0;
    for (int r = 0; r < 40; ++r) {
        for (int j = 0; j < (r ? 1 : 40); ++j) { wide_ci[at] = r ? r : j; wide_values[at++] = 1; }
        wide_rp[r + 1] = at;
    }
    rvsp_csr_matrix_t wide = {40, 40, at, wide_rp, wide_ci, wide_values,
                              RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    plans(&wide); /* Forces symbolic realloc growth beyond the initial 16 keys. */
    rvsp_bsr_matrix_t bsr_input; rvsp_sell_matrix_t sell_input; rvsp_csc_matrix_t csc_input;
    OK(rvsp_csr_to_bsr(&a, 2, 2, &bsr_input));
    OK(rvsp_csr_to_sell(&a, 2, 4, &sell_input)); OK(rvsp_csr_to_csc(&a, &csc_input));
    int8_t i8[] = {1, 2, 3, 4, 5}; double f64[] = {1, 2, 3, 4, 5};
    for (int kind = 0; kind < 13; ++kind) {
        int finished = 0;
        for (size_t failure = 0; failure < 64 && !finished; ++failure) {
            rvsp_csr_matrix_t c = {0}; rvsp_bsr_matrix_t b = {0};
            rvsp_sell_matrix_t s = {0}; rvsp_csc_matrix_t col = {0};
            rvsp_spgemm_options_t opts = {RVSP_BACKEND_HASH, RVSP_DTYPE_FP32, RVSP_DTYPE_FP32};
            int32_t ri[] = {0, 0, 1, 2, 2};
            rvsp_csr_matrix_t typed = a; float y[3];
            start(failure);
            rvsp_status_t status;
            if (kind == 0) status = rvsp_spgemm_csr(&a, &a, &c, &opts);
            else if (kind == 1) status = rvsp_coo_to_csr(3, 3, 5, ri, ci, v, RVSP_DTYPE_FP32, &c);
            else if (kind == 2) status = rvsp_csr_to_bsr(&a, 2, 2, &b);
            else if (kind == 3) status = rvsp_csr_to_sell(&a, 2, 4, &s);
            else if (kind == 4) status = rvsp_csr_to_csc(&a, &col);
            else if (kind == 5) status = rvsp_bsr_to_csr(&bsr_input, &c);
            else if (kind == 6) status = rvsp_sell_to_csr(&sell_input, &c);
            else if (kind == 7) status = rvsp_csc_to_csr(&csc_input, &c);
            else if (kind == 8) status = rvsp_coo_to_csc(3, 3, 5, ri, ci, v, RVSP_DTYPE_FP32, &col);
            else if (kind == 9) status = rvsp_spmv_sell_f32(&sell_input, v, y);
            else {
                opts.backend = RVSP_BACKEND_SCALAR;
                if (kind == 10) { typed.dtype = opts.input_dtype = RVSP_DTYPE_INT8;
                    opts.output_dtype = RVSP_DTYPE_INT32; typed.values = i8; }
                else if (kind == 11) { typed.dtype = opts.input_dtype = opts.output_dtype = RVSP_DTYPE_FP64; typed.values = f64; }
                status = rvsp_spgemm_csr(&typed, &typed, &c, &opts);
            }
            finished = calls <= failure;
            enabled = 0;
            CHECK(status == (finished ? RVSP_SUCCESS : RVSP_ERROR_ALLOCATION_FAILED));
            rvsp_csr_destroy(&c); rvsp_bsr_destroy(&b); rvsp_sell_destroy(&s); rvsp_csc_destroy(&col);
        }
        CHECK(finished);
    }
    rvsp_bsr_destroy(&bsr_input); rvsp_sell_destroy(&sell_input); rvsp_csc_destroy(&csc_input);
    puts("SpGEMM, conversion and validation allocation failure paths: PASS"); return 0;
}
#else
int main(void) { puts("SKIP: allocation fault injection requires GNU ld --wrap (CMake Linux)"); return 77; }
#endif
