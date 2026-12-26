/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Descriptor compute must reject aliased output/workspace buffers instead of
 * corrupting inputs or violating RVSP_RESTRICT, while still permitting A == B.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    /*
     * 2x2 matrices where A, B, and C = A * B all have rows=2, cols=2, nnz=3,
     * so C == A and C == B pass all shape and capacity checks:
     *   A = [[0, 1], [2, 3]] (row_ptr={0,1,3}, col_idx={1,0,1}, vals={1,2,3})
     *   B = [[4, 5], [6, 0]] (row_ptr={0,2,3}, col_idx={0,1,0}, vals={4,5,6})
     *   C = A * B = [[6, 0], [26, 10]] (row_ptr={0,1,3}, col_idx={0,0,1}, vals={6,26,10})
     */
    const int32_t a_rp_init[3] = {0, 1, 3};
    const int32_t a_ci_init[3] = {1, 0, 1};
    const float a_val_init[3] = {1.0f, 2.0f, 3.0f};

    const int32_t b_rp_init[3] = {0, 2, 3};
    const int32_t b_ci_init[3] = {0, 1, 0};
    const float b_val_init[3] = {4.0f, 5.0f, 6.0f};

    const int32_t want_rp[3] = {0, 1, 3};
    const int32_t want_ci[3] = {0, 0, 1};
    const float want_val[3] = {6.0f, 26.0f, 10.0f};

    int32_t a_rp[3], a_ci[3], b_rp[3], b_ci[3];
    float a_val[3], b_val[3];

    memcpy(a_rp, a_rp_init, sizeof(a_rp));
    memcpy(a_ci, a_ci_init, sizeof(a_ci));
    memcpy(a_val, a_val_init, sizeof(a_val));
    memcpy(b_rp, b_rp_init, sizeof(b_rp));
    memcpy(b_ci, b_ci_init, sizeof(b_ci));
    memcpy(b_val, b_val_init, sizeof(b_val));

    rvsp_csr_matrix_t A, B;
    check(rvsp_csr_create(&A, 2, 2, 3, a_rp, a_ci, a_val, RVSP_DTYPE_FP32)
              == RVSP_SUCCESS,
          "create A");
    check(rvsp_csr_create(&B, 2, 2, 3, b_rp, b_ci, b_val, RVSP_DTYPE_FP32)
              == RVSP_SUCCESS,
          "create B");

    rvsp_spgemm_descr_t descr = NULL;
    size_t ws_bytes = 0;
    int32_t c_nnz = 0;

    check(rvsp_spgemm_descr_create(&descr) == RVSP_SUCCESS, "descr_create");
    check(rvsp_spgemm_work_estimation(descr, &A, &B, &ws_bytes, &c_nnz)
              == RVSP_SUCCESS &&
              c_nnz == 3,
          "work_estimation reports c_nnz == 3");

    int32_t c_rp[3] = {0};
    int32_t c_ci[3] = {0};
    float c_val[3] = {0};
    void *ws = malloc(ws_bytes);
    check(ws != NULL, "allocate workspace");

    rvsp_csr_matrix_t C = {2, 2, 3, c_rp, c_ci, c_val,
                           RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};

    printf("struct and input buffer aliasing\n");

    check(rvsp_spgemm_compute(descr, &A, &B, &A, ws)
              == RVSP_ERROR_INVALID_ARGUMENT,
          "rejects C == A");
    check(rvsp_spgemm_compute(descr, &A, &B, &B, ws)
              == RVSP_ERROR_INVALID_ARGUMENT,
          "rejects C == B");

    {
        rvsp_csr_matrix_t alias = C;
        alias.row_ptr = A.row_ptr;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->row_ptr == A->row_ptr");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.col_idx = A.col_idx;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->col_idx == A->col_idx");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.values = A.values;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->values == A->values");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.row_ptr = B.row_ptr;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->row_ptr == B->row_ptr");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.col_idx = B.col_idx;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->col_idx == B->col_idx");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.values = B.values;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->values == B->values");
    }

    printf("\npartial overlap and writable-buffer aliasing\n");

    {
        /* Packed buffer where C->values overlaps B->values starting at index 1. */
        float shared[6];
        memcpy(shared, b_val_init, sizeof(b_val_init));
        rvsp_csr_matrix_t B_packed = B;
        B_packed.values = shared;
        rvsp_csr_matrix_t C_overlap = C;
        C_overlap.values = shared + 1;
        check(rvsp_spgemm_compute(descr, &A, &B_packed, &C_overlap, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects partially overlapping C->values and B->values");
        check(memcmp(shared, b_val_init, sizeof(b_val_init)) == 0,
              "rejected overlap leaves B->values untouched");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.col_idx = C.row_ptr;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->col_idx == C->row_ptr");
    }
    {
        rvsp_csr_matrix_t alias = C;
        alias.values = C.col_idx;
        check(rvsp_spgemm_compute(descr, &A, &B, &alias, ws)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects C->values == C->col_idx");
    }
    {
        /* Workspace overlapping C->values and A->values. */
        unsigned char *arena = malloc(ws_bytes + 64);
        check(arena != NULL, "allocate arena");
        rvsp_csr_matrix_t C_ws = C;
        C_ws.values = arena + 16;
        check(rvsp_spgemm_compute(descr, &A, &B, &C_ws, arena)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects workspace overlapping C->values");

        memcpy(arena + 16, a_val_init, sizeof(a_val_init));
        rvsp_csr_matrix_t A_ws = A;
        A_ws.values = arena + 16;
        check(rvsp_spgemm_compute(descr, &A_ws, &B, &C, arena)
                  == RVSP_ERROR_INVALID_ARGUMENT,
              "rejects workspace overlapping A->values");
        check(memcmp(arena + 16, a_val_init, sizeof(a_val_init)) == 0,
              "rejected workspace overlap leaves A->values untouched");
        free(arena);
    }

    /* Confirm none of the rejected calls mutated A or B. */
    check(memcmp(a_rp, a_rp_init, sizeof(a_rp)) == 0 &&
              memcmp(a_ci, a_ci_init, sizeof(a_ci)) == 0 &&
              memcmp(a_val, a_val_init, sizeof(a_val)) == 0,
          "A arrays untouched after rejected aliased calls");
    check(memcmp(b_rp, b_rp_init, sizeof(b_rp)) == 0 &&
              memcmp(b_ci, b_ci_init, sizeof(b_ci)) == 0 &&
              memcmp(b_val, b_val_init, sizeof(b_val)) == 0,
          "B arrays untouched after rejected aliased calls");

    /* Confirm the descriptor still computes cleanly on separate buffers. */
    check(rvsp_spgemm_compute(descr, &A, &B, &C, ws) == RVSP_SUCCESS,
          "valid compute succeeds after rejected aliased calls");
    int ok = (memcmp(c_rp, want_rp, sizeof(want_rp)) == 0) &&
             (memcmp(c_ci, want_ci, sizeof(want_ci)) == 0);
    for (int i = 0; i < 3; i++)
    {
        ok = ok && fabsf(c_val[i] - want_val[i]) < 1e-5f;
    }
    check(ok, "valid compute produces exact C = A * B");

    printf("\nvalid self-multiplication A == B\n");
    {
        /* A * A = [[2, 3], [6, 11]] (nnz = 4). */
        rvsp_spgemm_descr_t sq = NULL;
        size_t sq_ws_bytes = 0;
        int32_t sq_nnz = 0;
        check(rvsp_spgemm_descr_create(&sq) == RVSP_SUCCESS &&
                  rvsp_spgemm_work_estimation(sq, &A, &A, &sq_ws_bytes, &sq_nnz)
                      == RVSP_SUCCESS &&
                  sq_nnz == 4,
              "work_estimation succeeds for A == B");

        int32_t sq_rp[3] = {0};
        int32_t sq_ci[4] = {0};
        float sq_val[4] = {0};
        void *sq_ws = malloc(sq_ws_bytes);
        rvsp_csr_matrix_t C_sq = {2, 2, 4, sq_rp, sq_ci, sq_val,
                                  RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};

        check(rvsp_spgemm_compute(sq, &A, &A, &C_sq, sq_ws) == RVSP_SUCCESS,
              "compute permits A == B when C and workspace are distinct");

        const float want_sq[4] = {2.0f, 3.0f, 6.0f, 11.0f};
        const int32_t want_sq_ci[4] = {0, 1, 0, 1};
        int sq_ok = (sq_rp[0] == 0 && sq_rp[1] == 2 && sq_rp[2] == 4);
        for (int i = 0; i < 4; i++)
        {
            sq_ok = sq_ok && (sq_ci[i] == want_sq_ci[i]) &&
                    fabsf(sq_val[i] - want_sq[i]) < 1e-5f;
        }
        check(sq_ok, "A * A values and structure are exact");

        free(sq_ws);
        rvsp_spgemm_descr_destroy(sq);
    }

    printf("\nzero-nnz output with shared dummy storage\n");
    {
        /*
         * Disjoint A and B so C = A * B has c_nnz == 0:
         *   A = [[1, 0], [0, 0]] (col 0 only)
         *   B = [[0, 0], [0, 1]] (row 1 only)
         * When c_nnz == 0, C->col_idx and C->values are not written, so
         * sharing a dummy non-NULL buffer with an input is harmless as long as
         * C->row_ptr and workspace do not alias.
         */
        int32_t za_rp[3] = {0, 1, 1}, za_ci[1] = {0};
        float za_val[1] = {1.0f};
        int32_t zb_rp[3] = {0, 0, 1}, zb_ci[1] = {1};
        float zb_val[1] = {1.0f};
        int32_t zc_rp[3] = {9, 9, 9};

        rvsp_csr_matrix_t ZA = {2, 2, 1, za_rp, za_ci, za_val,
                                RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t ZB = {2, 2, 1, zb_rp, zb_ci, zb_val,
                                RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
        rvsp_csr_matrix_t ZC = {2, 2, 0, zc_rp, za_ci, za_val,
                                RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};

        rvsp_spgemm_descr_t zd = NULL;
        size_t zws_bytes = 0;
        int32_t znnz = -1;
        check(rvsp_spgemm_descr_create(&zd) == RVSP_SUCCESS &&
                  rvsp_spgemm_work_estimation(zd, &ZA, &ZB, &zws_bytes, &znnz)
                      == RVSP_SUCCESS &&
                  znnz == 0,
              "work_estimation reports c_nnz == 0");

        void *zws = malloc(zws_bytes);
        check(rvsp_spgemm_compute(zd, &ZA, &ZB, &ZC, zws) == RVSP_SUCCESS &&
                  zc_rp[0] == 0 && zc_rp[1] == 0 && zc_rp[2] == 0,
              "zero-nnz compute allows unreferenced col_idx/values");

        /* Even for c_nnz == 0, C->row_ptr aliasing A->row_ptr must fail. */
        rvsp_csr_matrix_t ZC_bad = ZC;
        ZC_bad.row_ptr = za_rp;
        check(rvsp_spgemm_compute(zd, &ZA, &ZB, &ZC_bad, zws)
                  == RVSP_ERROR_INVALID_ARGUMENT &&
                  za_rp[1] == 1 && za_rp[2] == 1,
              "zero-nnz compute still rejects C->row_ptr == A->row_ptr");

        free(zws);
        rvsp_spgemm_descr_destroy(zd);
    }

    free(ws);
    rvsp_spgemm_descr_destroy(descr);

    printf("\ntest_spgemm_descr_alias_f32: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
