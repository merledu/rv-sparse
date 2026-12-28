/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Regression tests for rvsp_spgemm_csr() dtype option dispatch.
 *
 * Ensures RVSP_BACKEND_RVV_INTRINSICS honors options->input_dtype and
 * options->output_dtype consistently with RVSP_BACKEND_SCALAR instead of
 * dispatching solely on the operand dtypes.
 */

#include <stdio.h>

#include "rv_sparse.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what)
{
    checks++;
    printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond)
    {
        failures++;
    }
}

int main(void)
{
    int32_t rp[] = {0, 1};
    int32_t ci[] = {0};
    float vf[] = {3.0f};
    double vd[] = {3.0};
    int8_t vi[] = {3};

    rvsp_csr_matrix_t Af, Bf, Ad, Bd, Ai, Bi, C = {0};
    rvsp_status_t st;

    check(rvsp_csr_create(&Af, 1, 1, 1, rp, ci, vf, RVSP_DTYPE_FP32) == RVSP_SUCCESS,
          "create FP32 A");
    check(rvsp_csr_create(&Bf, 1, 1, 1, rp, ci, vf, RVSP_DTYPE_FP32) == RVSP_SUCCESS,
          "create FP32 B");
    check(rvsp_csr_create(&Ad, 1, 1, 1, rp, ci, vd, RVSP_DTYPE_FP64) == RVSP_SUCCESS,
          "create FP64 A");
    check(rvsp_csr_create(&Bd, 1, 1, 1, rp, ci, vd, RVSP_DTYPE_FP64) == RVSP_SUCCESS,
          "create FP64 B");
    check(rvsp_csr_create(&Ai, 1, 1, 1, rp, ci, vi, RVSP_DTYPE_INT8) == RVSP_SUCCESS,
          "create INT8 A");
    check(rvsp_csr_create(&Bi, 1, 1, 1, rp, ci, vi, RVSP_DTYPE_INT8) == RVSP_SUCCESS,
          "create INT8 B");

    printf("mismatched options vs operand dtypes\n");

    /* RVV + INT8 operands, caller requested FP32 -> FP32 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_FP32,
            .output_dtype = RVSP_DTYPE_FP32};
        st = rvsp_spgemm_csr(&Ai, &Bi, &C, &opt);
        check(st == RVSP_ERROR_UNSUPPORTED_DTYPE,
              "RVV rejects INT8 operands when options request FP32->FP32");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    /* RVV + FP32 operands, caller requested unsupported FP32 -> INT32 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_FP32,
            .output_dtype = RVSP_DTYPE_INT32};
        st = rvsp_spgemm_csr(&Af, &Bf, &C, &opt);
        check(st == RVSP_ERROR_UNSUPPORTED_BACKEND,
              "RVV rejects unsupported options FP32->INT32");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    /* RVV + FP64 operands, caller requested INT8 -> INT32 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_INT8,
            .output_dtype = RVSP_DTYPE_INT32};
        st = rvsp_spgemm_csr(&Ad, &Bd, &C, &opt);
        check(st != RVSP_SUCCESS,
              "RVV rejects FP64 operands when options request INT8->INT32");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    /* RVV + INT8 operands, caller requested FP64 -> FP64 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_FP64,
            .output_dtype = RVSP_DTYPE_FP64};
        st = rvsp_spgemm_csr(&Ai, &Bi, &C, &opt);
        check(st != RVSP_SUCCESS,
              "RVV rejects INT8 operands when options request FP64->FP64");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    /* Matching SCALAR baseline check */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_SCALAR,
            .input_dtype = RVSP_DTYPE_FP32,
            .output_dtype = RVSP_DTYPE_FP32};
        st = rvsp_spgemm_csr(&Ai, &Bi, &C, &opt);
        check(st == RVSP_ERROR_UNSUPPORTED_DTYPE,
              "SCALAR rejects INT8 operands when options request FP32->FP32");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    printf("matching RVV options\n");

    /* Valid RVV INT8 -> INT32 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_INT8,
            .output_dtype = RVSP_DTYPE_INT32};
        st = rvsp_spgemm_csr(&Ai, &Bi, &C, &opt);
        check(st == RVSP_SUCCESS && C.dtype == RVSP_DTYPE_INT32,
              "RVV accepts matching INT8->INT32");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    /* Valid RVV FP64 -> FP64 */
    {
        rvsp_spgemm_options_t opt = {
            .backend = RVSP_BACKEND_RVV_INTRINSICS,
            .input_dtype = RVSP_DTYPE_FP64,
            .output_dtype = RVSP_DTYPE_FP64};
        st = rvsp_spgemm_csr(&Ad, &Bd, &C, &opt);
        check(st == RVSP_SUCCESS && C.dtype == RVSP_DTYPE_FP64,
              "RVV accepts matching FP64->FP64");
        if (st == RVSP_SUCCESS)
        {
            rvsp_csr_destroy(&C);
        }
    }

    printf("\ntest_spgemm_dispatch_dtypes: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
