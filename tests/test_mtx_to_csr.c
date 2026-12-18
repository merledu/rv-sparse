/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Matrix Market symmetry expansion in assemble_csr_matrix().
 *
 * Symmetric and skew-symmetric files store one triangle. The reader must
 * rebuild the other one, with the values negated for skew-symmetric files.
 */

#include <stdio.h>
#include <stdlib.h>

#include "mtx_to_csr_formatter.h"

#define MTX_TMP_PATH "test_mtx_to_csr.tmp"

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

static int write_file(const char *path, const char *text)
{
    FILE *f = fopen(path, "w");

    if (f == NULL)
    {
        return 0;
    }

    fputs(text, f);
    fclose(f);

    return 1;
}

/* Loads text through the reader and compares it with the expected CSR. */
static void check_mtx(
    const char *name,
    const char *text,
    int rows,
    const int *row_ptr,
    int nnz,
    const int *col_idx,
    const float *values)
{
    printf("%s\n", name);

    if (!write_file(MTX_TMP_PATH, text))
    {
        check(0, "write temporary .mtx file");
        return;
    }

    struct CSR m = assemble_csr_matrix(MTX_TMP_PATH);
    remove(MTX_TMP_PATH);

    if (m.row_ptr == NULL || m.col_ind == NULL || m.val == NULL)
    {
        check(0, "file is read");
        return;
    }

    const int *rp = (const int *)m.row_ptr->data;
    const int *ci = (const int *)m.col_ind->data;
    const float *vv = (const float *)m.val->data;

    int same_row_ptr = (int)vector_size(m.row_ptr) == rows + 1;

    for (int i = 0; same_row_ptr && i <= rows; i++)
    {
        same_row_ptr = rp[i] == row_ptr[i];
    }

    check(same_row_ptr, "row_ptr matches the full matrix");

    int same_entries = (int)vector_size(m.col_ind) == nnz &&
                       (int)vector_size(m.val) == nnz;

    for (int i = 0; same_entries && i < nnz; i++)
    {
        same_entries = ci[i] == col_idx[i] && vv[i] == values[i];
    }

    check(same_entries, "column indices and values match the full matrix");

    vector_free(m.row_ptr);
    vector_free(m.col_ind);
    vector_free(m.val);
}

int main(void)
{
    /*
     * [ 2.0  4.0  0.0 ]
     * [ 4.0  0.0 -1.5 ]
     * [ 0.0 -1.5  0.0 ]
     */
    static const int sym_row_ptr[] = {0, 2, 4, 5};
    static const int sym_col_idx[] = {0, 1, 0, 2, 1};
    static const float sym_values[] = {2.0f, 4.0f, 4.0f, -1.5f, -1.5f};

    check_mtx("symmetric",
              "%%MatrixMarket matrix coordinate real symmetric\n"
              "3 3 3\n"
              "1 1 2.0\n"
              "2 1 4.0\n"
              "3 2 -1.5\n",
              3, sym_row_ptr, 5, sym_col_idx, sym_values);

    /*
     * [ 0.0 -4.0  0.0 ]
     * [ 4.0  0.0  1.5 ]
     * [ 0.0 -1.5  0.0 ]
     */
    static const int skew_row_ptr[] = {0, 1, 3, 4};
    static const int skew_col_idx[] = {1, 0, 2, 1};
    static const float skew_values[] = {-4.0f, 4.0f, 1.5f, -1.5f};

    check_mtx("skew-symmetric",
              "%%MatrixMarket matrix coordinate real skew-symmetric\n"
              "3 3 2\n"
              "2 1 4.0\n"
              "3 2 -1.5\n",
              3, skew_row_ptr, 4, skew_col_idx, skew_values);

    printf("\ntest_mtx_to_csr: %s  (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
