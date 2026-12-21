/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Output structure across a range of B widths.
 *
 * The symbolic fill decides C's column order. Its cost and its edge cases
 * depend on the width of B (radix digit count, and with
 * RVSP_SYMBOLIC_BITMAP=1, how many words each bitmap level has), so this
 * test runs the same shapes at widths on both sides of 64, 4096 and 262144
 * columns, and compares C against an independent reference.
 *
 * Values are small integers, so every sum is exact and C can be compared
 * bit for bit whatever order the kernel accumulates in.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rv_sparse.h"

static int failures = 0;
static int checks = 0;

static void check(int cond, const char *what, int32_t width)
{
    checks++;
    printf("  [%s] width %-7d %s\n", cond ? "ok  " : "FAIL", width, what);
    if (!cond)
    {
        failures++;
    }
}

static uint64_t rng_state;

static uint32_t rng(void)
{
    rng_state = rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(rng_state >> 33);
}

static int cmp_i32(const void *a, const void *b)
{
    const int32_t x = *(const int32_t *)a;
    const int32_t y = *(const int32_t *)b;
    return (x > y) - (x < y);
}

typedef struct
{
    int32_t rows;
    int32_t cols;
    int32_t *row_ptr;
    int32_t *col_idx;
    float *values;
} host_csr_t;

static void host_free(host_csr_t *m)
{
    free(m->row_ptr);
    free(m->col_idx);
    free(m->values);
}

/*
 * Random canonical CSR. Row r gets up to max_len distinct sorted columns.
 * Every fourth row is left empty, and if force_edges is set, row 1 holds the
 * first and last column so the extremes of the width are always exercised.
 */
static host_csr_t make_csr(int32_t rows, int32_t cols, int32_t max_len,
                           int force_edges)
{
    host_csr_t m = { rows, cols, NULL, NULL, NULL };
    int32_t cap = rows * (max_len < cols ? max_len : cols) + 2;

    m.row_ptr = calloc((size_t)rows + 1, sizeof(int32_t));
    m.col_idx = malloc((size_t)cap * sizeof(int32_t));
    m.values = malloc((size_t)cap * sizeof(float));

    int32_t nnz = 0;

    for (int32_t r = 0; r < rows; r++)
    {
        int32_t *row = &m.col_idx[nnz];
        int32_t len = (r % 4 == 3) ? 0 : (int32_t)(rng() % (uint32_t)(max_len + 1));

        if (len > cols)
        {
            len = cols;
        }

        int32_t got = 0;

        if (force_edges && r == 1)
        {
            row[got++] = 0;
            if (cols > 1)
            {
                row[got++] = cols - 1;
            }
        }

        while (got < len)
        {
            const int32_t c = (int32_t)(rng() % (uint32_t)cols);
            int dup = 0;

            for (int32_t j = 0; j < got; j++)
            {
                dup |= (row[j] == c);
            }

            if (!dup)
            {
                row[got++] = c;
            }
        }

        qsort(row, (size_t)got, sizeof(int32_t), cmp_i32);

        for (int32_t j = 0; j < got; j++)
        {
            m.values[nnz + j] = (float)(1 + rng() % 4);
        }

        nnz += got;
        m.row_ptr[r + 1] = nnz;
    }

    return m;
}

/* Reference C = A * B: expand each row's products, sort by column, merge. */
static host_csr_t reference(const host_csr_t *A, const host_csr_t *B)
{
    host_csr_t C = { A->rows, B->cols, NULL, NULL, NULL };
    int64_t cap = 1;

    for (int32_t r = 0; r < A->rows; r++)
    {
        for (int32_t ap = A->row_ptr[r]; ap < A->row_ptr[r + 1]; ap++)
        {
            const int32_t k = A->col_idx[ap];
            cap += B->row_ptr[k + 1] - B->row_ptr[k];
        }
    }

    C.row_ptr = calloc((size_t)A->rows + 1, sizeof(int32_t));
    C.col_idx = malloc((size_t)cap * sizeof(int32_t));
    C.values = malloc((size_t)cap * sizeof(float));

    int64_t *keys = malloc((size_t)cap * sizeof(int64_t));
    int32_t nnz = 0;

    for (int32_t r = 0; r < A->rows; r++)
    {
        int32_t n = 0;

        for (int32_t ap = A->row_ptr[r]; ap < A->row_ptr[r + 1]; ap++)
        {
            const int32_t k = A->col_idx[ap];

            for (int32_t bp = B->row_ptr[k]; bp < B->row_ptr[k + 1]; bp++)
            {
                /* Pack the column above the product so one sort groups them.
                 * Products are at most 16, so they fit in the low bits. */
                const int64_t prod =
                    (int64_t)(A->values[ap] * B->values[bp]);
                keys[n++] = ((int64_t)B->col_idx[bp] << 8) | prod;
            }
        }

        /* Insertion sort is plenty for test-sized rows. */
        for (int32_t i = 1; i < n; i++)
        {
            const int64_t key = keys[i];
            int32_t j = i - 1;

            while (j >= 0 && keys[j] > key)
            {
                keys[j + 1] = keys[j];
                j--;
            }

            keys[j + 1] = key;
        }

        for (int32_t i = 0; i < n; i++)
        {
            const int32_t col = (int32_t)(keys[i] >> 8);
            const float prod = (float)(keys[i] & 0xff);

            if (nnz > C.row_ptr[r] && C.col_idx[nnz - 1] == col)
            {
                C.values[nnz - 1] += prod;
            }
            else
            {
                C.col_idx[nnz] = col;
                C.values[nnz] = prod;
                nnz++;
            }
        }

        C.row_ptr[r + 1] = nnz;
    }

    free(keys);
    return C;
}

/* Checks C = A * B on both API paths, then frees A and B. */
static void compare(host_csr_t A, host_csr_t B, const char *label)
{
    const int32_t width = B.cols;
    host_csr_t R = reference(&A, &B);

    rvsp_csr_matrix_t a, b, c;
    memset(&c, 0, sizeof(c));

    const int created =
        rvsp_csr_create(&a, A.rows, A.cols, A.row_ptr[A.rows], A.row_ptr,
                        A.col_idx, A.values, RVSP_DTYPE_FP32) == RVSP_SUCCESS &&
        rvsp_csr_create(&b, B.rows, B.cols, B.row_ptr[B.rows], B.row_ptr,
                        B.col_idx, B.values, RVSP_DTYPE_FP32) == RVSP_SUCCESS;

    const rvsp_spgemm_options_t options = {
        .backend = RVSP_BACKEND_SCALAR,
        .input_dtype = RVSP_DTYPE_FP32,
        .output_dtype = RVSP_DTYPE_FP32,
    };

    const int ran = created && rvsp_spgemm_csr(&a, &b, &c, &options) == RVSP_SUCCESS;

    int match = ran && c.rows == R.rows && c.cols == R.cols &&
                c.nnz == R.row_ptr[R.rows];

    if (match)
    {
        match = !memcmp(c.row_ptr, R.row_ptr, (size_t)(R.rows + 1) * sizeof(int32_t)) &&
                !memcmp(c.col_idx, R.col_idx, (size_t)c.nnz * sizeof(int32_t)) &&
                !memcmp(c.values, R.values, (size_t)c.nnz * sizeof(float));
    }

    check(match, label, width);

    if (ran)
    {
        rvsp_csr_destroy(&c);
    }

    /*
     * Descriptor path with a caller workspace full of garbage. The library
     * zeroes what it needs itself, so the result must not depend on what the
     * buffer held before. A partly cleared accumulator or bitmap shows up
     * here as extra columns or an out-of-bounds write.
     */
    int descr_ok = 0;
    rvsp_spgemm_descr_t descr = NULL;
    size_t ws_bytes = 0;
    int32_t c_nnz = 0;

    if (created &&
        rvsp_spgemm_descr_create(&descr) == RVSP_SUCCESS &&
        rvsp_spgemm_work_estimation(descr, &a, &b, &ws_bytes, &c_nnz) == RVSP_SUCCESS &&
        c_nnz == R.row_ptr[R.rows])
    {
        const size_t alloc = c_nnz > 0 ? (size_t)c_nnz : 1;
        rvsp_csr_matrix_t cd;

        cd.rows = A.rows;
        cd.cols = B.cols;
        cd.nnz = c_nnz;
        cd.row_ptr = malloc(((size_t)A.rows + 1) * sizeof(int32_t));
        cd.col_idx = malloc(alloc * sizeof(int32_t));
        cd.values = malloc(alloc * sizeof(float));
        cd.dtype = RVSP_DTYPE_FP32;
        cd.format = RVSP_FORMAT_CSR;
        cd.owns_data = 0;

        void *ws = malloc(ws_bytes);

        if (cd.row_ptr && cd.col_idx && cd.values && ws)
        {
            memset(ws, 0xa5, ws_bytes);

            descr_ok =
                rvsp_spgemm_compute(descr, &a, &b, &cd, ws) == RVSP_SUCCESS &&
                !memcmp(cd.row_ptr, R.row_ptr, (size_t)(R.rows + 1) * sizeof(int32_t)) &&
                !memcmp(cd.col_idx, R.col_idx, (size_t)c_nnz * sizeof(int32_t)) &&
                !memcmp(cd.values, R.values, (size_t)c_nnz * sizeof(float));
        }

        free(cd.row_ptr);
        free(cd.col_idx);
        free(cd.values);
        free(ws);
    }

    rvsp_spgemm_descr_destroy(descr);
    check(descr_ok, "descriptor path matches, garbage-filled workspace", width);

    host_free(&A);
    host_free(&B);
    host_free(&R);
}

static void run_case(int32_t width, int32_t a_rows, int32_t inner,
                     int32_t a_len, int32_t b_len, const char *label)
{
    host_csr_t A = make_csr(a_rows, inner, a_len, 0);
    host_csr_t B = make_csr(inner, width, b_len, 1);

    compare(A, B, label);
}

/*
 * Output rows of 39, 40, 41 and 200 entries in turn, so neighbouring rows fall
 * on both sides of the sort's 40-entry cutoff and a row that leaves state
 * behind corrupts the next. Each row joins two B rows, the upper columns
 * first, sharing one column, so it needs both a sort and a duplicate check.
 */
static void run_boundary(int32_t width)
{
    static const int32_t lens[] = { 39, 40, 41, 200 };
    enum { ROWS = 40 };
    host_csr_t A = { ROWS, 2 * ROWS, NULL, NULL, NULL };
    host_csr_t B = { 2 * ROWS, width, NULL, NULL, NULL };

    A.row_ptr = calloc(ROWS + 1, sizeof(int32_t));
    A.col_idx = malloc(2 * ROWS * sizeof(int32_t));
    A.values = malloc(2 * ROWS * sizeof(float));
    B.row_ptr = calloc(2 * ROWS + 1, sizeof(int32_t));
    B.col_idx = malloc(ROWS * 201 * sizeof(int32_t));
    B.values = malloc(ROWS * 201 * sizeof(float));

    int32_t nnz = 0;

    for (int32_t r = 0; r < ROWS; r++)
    {
        const int32_t len = lens[r % 4];
        const int32_t step = (width - 1) / len;
        const int32_t mid = len / 2;

        for (int32_t half = 0; half < 2; half++)
        {
            const int32_t from = half == 0 ? mid : 0;
            const int32_t to = half == 0 ? len - 1 : mid;

            for (int32_t i = from; i <= to; i++)
            {
                B.col_idx[nnz] = i * step + r % step;
                B.values[nnz++] = 1.0f;
            }

            B.row_ptr[2 * r + half + 1] = nnz;
            A.col_idx[2 * r + half] = 2 * r + half;
            A.values[2 * r + half] = (float)(half + 1);
        }

        A.row_ptr[r + 1] = 2 * (r + 1);
    }

    compare(A, B, "C matches the reference");
}

int main(void)
{
    /* Widths straddle one l0 word, one l1 word and one l2 word of the
     * bitmap fill, and the one- to three-digit radix boundaries. */
    static const int32_t widths[] = {
        1, 2, 63, 64, 65, 255, 256, 257, 4095, 4096, 4097,
        65535, 65536, 65537, 262143, 262144, 262145, 1000003
    };

    rng_state = 42;

    printf("sparse rows (short output rows, insertion sort path)\n");
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
    {
        run_case(widths[i], 40, 30, 3, 5, "C matches the reference");
    }

    printf("\nmedium rows (radix sort path)\n");
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); i++)
    {
        run_case(widths[i], 40, 60, 12, 12, "C matches the reference");
    }

    printf("\nnear-dense rows (output row covers most of a narrow B)\n");
    {
        static const int32_t narrow[] = { 64, 65, 200, 4096 };

        for (size_t i = 0; i < sizeof(narrow) / sizeof(narrow[0]); i++)
        {
            run_case(narrow[i], 12, 40, 40, narrow[i] * 3 / 4,
                     "C matches the reference");
        }
    }

    printf("\nrows on both sides of the 40-entry sort cutoff\n");
    run_boundary(1000);
    run_boundary(5000);
    run_boundary(300000);

    printf("\ntest_symbolic_widths_f32: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
