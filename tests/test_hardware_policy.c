/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "../src/core/hardware_policy.h"
#include "rv_sparse.h"
#include "test_helpers.h"
int main(void)
{
    CHECK(!rvsp_linux_vector_policy_allows(0, 2, 0));
    CHECK(!rvsp_linux_vector_policy_allows(1, 1, 0));
    CHECK(!rvsp_linux_vector_policy_allows(1, 1 | (2 << 2), 0));
    CHECK(rvsp_linux_vector_policy_allows(1, 0, 0));
    CHECK(rvsp_linux_vector_policy_allows(1, 2, 0));
    CHECK(rvsp_linux_vector_policy_allows(1, -1, EINVAL));
    CHECK(rvsp_linux_vector_policy_allows(1, -1, ENOSYS));
    CHECK(!rvsp_linux_vector_policy_allows(1, -1, EPERM));
    CHECK(!rvsp_linux_vector_policy_allows(1, -1, EACCES));
    if (!rvsp_rvv_available()) {
        int32_t rp[] = {0, 1}, ci[] = {0}; int8_t i8[] = {2}; double f64[] = {2};
        rvsp_csr_matrix_t a = {1, 1, 1, rp, ci, i8, RVSP_DTYPE_INT8, RVSP_FORMAT_CSR, 0}, c;
        rvsp_spgemm_options_t opts = {RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_INT8, RVSP_DTYPE_INT32};
        CHECK(rvsp_spgemm_csr(&a, &a, &c, &opts) == RVSP_ERROR_UNSUPPORTED_BACKEND);
        a.values = f64; a.dtype = opts.input_dtype = opts.output_dtype = RVSP_DTYPE_FP64;
        CHECK(rvsp_spgemm_csr(&a, &a, &c, &opts) == RVSP_ERROR_UNSUPPORTED_BACKEND);
    }
    {
        int32_t rp[] = {0, 1}, ci[] = {0}; int8_t i8[] = {2}; double f64[] = {2};
        rvsp_csr_matrix_t a = {1, 1, 1, rp, ci, i8, RVSP_DTYPE_INT8, RVSP_FORMAT_CSR, 0}, b = a, c;
        b.cols = INT32_MAX;
        rvsp_spgemm_options_t opts = {RVSP_BACKEND_RVV_INTRINSICS, RVSP_DTYPE_INT8, RVSP_DTYPE_INT32};
        CHECK(rvsp_spgemm_csr(&a, &b, &c, &opts) == RVSP_ERROR_UNSUPPORTED_BACKEND);
        a.dtype = b.dtype = opts.input_dtype = opts.output_dtype = RVSP_DTYPE_FP64;
        a.values = b.values = f64;
        CHECK(rvsp_spgemm_csr(&a, &b, &c, &opts) == RVSP_ERROR_UNSUPPORTED_BACKEND);
    }
    puts("Linux vector state policy and denied capability queries: PASS");
    return 0;
}
