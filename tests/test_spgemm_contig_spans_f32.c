/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Verifies every available SpGEMM strategy against scalar on mixed irregular
 * and contiguous column spans, including runs preceded by scattered prefixes,
 * runs straddling the 256-entry scan-ahead boundary, and long scattered tails.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "rv_sparse.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what)
{
    checks++;
    if (!cond)
    {
        failures++;
        printf("    FAIL  %s\n", what);
    }
}

static const struct
{
    rvsp_spgemm_algo_t algo;
    const char *name;
} STRATEGIES[] = {
    {RVSP_SPGEMM_ALGO_RVV, "rvv"},
    {RVSP_SPGEMM_ALGO_CONTIG, "contig"},
    {RVSP_SPGEMM_ALGO_ADAPTIVE, "adaptive"},
};

static int run_algo(const rvsp_csr_matrix_t *A,
                    const rvsp_csr_matrix_t *B,
                    rvsp_spgemm_algo_t algo,
                    int32_t **rp_out,
                    int32_t **ci_out,
                    float **val_out,
                    int32_t *nnz_out)
{
    rvsp_spgemm_descr_t descr = NULL;
    if (rvsp_spgemm_descr_create(&descr) != RVSP_SUCCESS)
    {
        return -1;
    }

    rvsp_status_t st = rvsp_spgemm_set_algo(descr, algo);
    if (st == RVSP_ERROR_UNSUPPORTED_BACKEND)
    {
        rvsp_spgemm_descr_destroy(descr);
        return 0;
    }
    if (st != RVSP_SUCCESS)
    {
        rvsp_spgemm_descr_destroy(descr);
        return -1;
    }

    size_t ws_bytes = 0;
    int32_t c_nnz = 0;
    if (rvsp_spgemm_work_estimation(descr, A, B, &ws_bytes, &c_nnz)
        != RVSP_SUCCESS)
    {
        rvsp_spgemm_descr_destroy(descr);
        return -1;
    }

    const size_t alloc = c_nnz > 0 ? (size_t)c_nnz : 1;
    int32_t *rp = malloc(((size_t)A->rows + 1) * sizeof(int32_t));
    int32_t *ci = malloc(alloc * sizeof(int32_t));
    float *val = malloc(alloc * sizeof(float));
    void *ws = malloc(ws_bytes);

    if (!rp || !ci || !val || !ws)
    {
        free(rp);
        free(ci);
        free(val);
        free(ws);
        rvsp_spgemm_descr_destroy(descr);
        return -1;
    }

    rvsp_csr_matrix_t C = {
        A->rows, B->cols, c_nnz, rp, ci, val,
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0
    };

    st = rvsp_spgemm_compute(descr, A, B, &C, ws);
    free(ws);
    rvsp_spgemm_descr_destroy(descr);

    if (st != RVSP_SUCCESS)
    {
        free(rp);
        free(ci);
        free(val);
        return -1;
    }

    *rp_out = rp;
    *ci_out = ci;
    *val_out = val;
    *nnz_out = C.nnz;
    return 1;
}

int main(void)
{
    /*
     * Build B (5 x 1200) with distinct row patterns that exercise every path
     * of rvsp_next_contig_run / rvsp_accum_row:
     *   row 0: 5 scattered + 16 contiguous + 20 scattered + 12 contiguous
     *   row 1: 252 scattered + 40 contiguous (run starts at i=252, straddling
     *          the RVSP_CONTIG_SCAN_AHEAD=256 boundary) + 7 scattered
     *   row 2: 300 purely scattered (exceeds scan-ahead with zero runs)
     *   row 3: short 7-element contiguous (just below RVSP_CONTIG_MIN=8)
     *   row 4: 8-element contiguous at offset 0 followed by 3 scattered
     */
    const int32_t b_rows = 5;
    const int32_t b_cols = 1200;

    int32_t b_rp[6] = {0};
    int32_t b_ci[1024];
    float b_val[1024];
    int32_t p = 0;

    /* Row 0: mixed prefixes, gather-sized gap (>=16), and two runs */
    for (int32_t i = 0; i < 5; i++)
    {
        b_ci[p] = i * 3;
        b_val[p++] = 1.0f + 0.1f * (float)i;
    }
    for (int32_t i = 0; i < 16; i++)
    {
        b_ci[p] = 20 + i;
        b_val[p++] = 2.0f + 0.05f * (float)i;
    }
    for (int32_t i = 0; i < 20; i++)
    {
        b_ci[p] = 40 + i * 3;
        b_val[p++] = -1.5f + 0.07f * (float)i;
    }
    for (int32_t i = 0; i < 12; i++)
    {
        b_ci[p] = 120 + i;
        b_val[p++] = 0.75f + 0.1f * (float)i;
    }
    b_rp[1] = p;

    /* Row 1: 252 scattered, then 40 contiguous starting at index 252, then 7 scattered */
    for (int32_t i = 0; i < 252; i++)
    {
        b_ci[p] = i * 2;
        b_val[p++] = 0.5f + 0.01f * (float)(i % 17);
    }
    for (int32_t i = 0; i < 40; i++)
    {
        b_ci[p] = 520 + i;
        b_val[p++] = 3.0f - 0.02f * (float)i;
    }
    for (int32_t i = 0; i < 7; i++)
    {
        b_ci[p] = 600 + i * 5;
        b_val[p++] = -0.25f * (float)(i + 1);
    }
    b_rp[2] = p;

    /* Row 2: 300 purely scattered (> 256 scan-ahead, no runs) */
    for (int32_t i = 0; i < 300; i++)
    {
        b_ci[p] = i * 3 + 1;
        b_val[p++] = 0.25f + 0.03f * (float)(i % 13);
    }
    b_rp[3] = p;

    /* Row 3: 7 consecutive (below RVSP_CONTIG_MIN=8) */
    for (int32_t i = 0; i < 7; i++)
    {
        b_ci[p] = 100 + i;
        b_val[p++] = 4.0f + (float)i;
    }
    b_rp[4] = p;

    /* Row 4: 8 consecutive at offset 0 + 3 scattered */
    for (int32_t i = 0; i < 8; i++)
    {
        b_ci[p] = 20 + i;
        b_val[p++] = -2.0f + 0.25f * (float)i;
    }
    for (int32_t i = 0; i < 3; i++)
    {
        b_ci[p] = 700 + i * 4;
        b_val[p++] = 1.25f * (float)(i + 1);
    }
    b_rp[5] = p;

    /* A (3 x 5) combines overlapping B rows to test accumulation across patterns */
    int32_t a_rp[4] = {0, 3, 6, 8};
    int32_t a_ci[8] = {0, 1, 4, 1, 2, 3, 0, 2};
    float a_val[8] = {1.5f, -0.75f, 2.0f, 0.5f, 1.25f, -1.0f, 0.8f, 0.4f};

    rvsp_csr_matrix_t A = {3, 5, 8, a_rp, a_ci, a_val,
                           RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t B = {b_rows, b_cols, p, b_rp, b_ci, b_val,
                           RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 0};

    int32_t *ref_rp = NULL, *ref_ci = NULL, ref_nnz = 0;
    float *ref_val = NULL;
    check(run_algo(&A, &B, RVSP_SPGEMM_ALGO_DEFAULT,
                   &ref_rp, &ref_ci, &ref_val, &ref_nnz) == 1,
          "scalar reference succeeds");

    int skipped = 0;
    for (size_t s = 0; s < sizeof(STRATEGIES) / sizeof(STRATEGIES[0]); s++)
    {
        int32_t *rp = NULL, *ci = NULL, nnz = 0;
        float *val = NULL;
        int rc = run_algo(&A, &B, STRATEGIES[s].algo, &rp, &ci, &val, &nnz);
        if (rc == 0)
        {
            printf("  %-9s skipped, not provided by this build\n",
                   STRATEGIES[s].name);
            skipped++;
            continue;
        }
        check(rc == 1, STRATEGIES[s].name);
        if (rc != 1)
        {
            continue;
        }

        int struct_ok = (nnz == ref_nnz);
        for (int32_t i = 0; struct_ok && i <= A.rows; i++)
        {
            struct_ok = (rp[i] == ref_rp[i]);
        }
        for (int32_t i = 0; struct_ok && i < ref_nnz; i++)
        {
            struct_ok = (ci[i] == ref_ci[i]);
        }
        check(struct_ok, "structure matches scalar exactly");

        int vals_ok = 1;
        for (int32_t i = 0; vals_ok && i < ref_nnz; i++)
        {
            const float diff = fabsf(val[i] - ref_val[i]);
            vals_ok = diff <= 1e-5f + 1e-4f * fabsf(ref_val[i]);
        }
        check(vals_ok, "values match scalar within tolerance");
        printf("  %-9s ok (%d nnz)\n", STRATEGIES[s].name, nnz);

        free(rp);
        free(ci);
        free(val);
    }

    free(ref_rp);
    free(ref_ci);
    free(ref_val);

    printf("\ntest_spgemm_contig_spans_f32: %s  (%d checks, %d failed, "
           "%d strategies skipped)\n",
           failures ? "FAIL" : "PASS", checks, failures, skipped);

    return failures ? 1 : 0;
}
