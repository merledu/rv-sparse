/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * Regression tests for Matrix Market banner and dimension validation.
 */

#include <math.h>
#include <stdio.h>
#include "mtx_to_csr_formatter.h"
#include "vec.h"

#define TMP_MTX "test_mtx_banner.tmp"

static int checks = 0, failures = 0;

static void check(int cond, const char *what) {
    checks++;
    printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) failures++;
}

static struct CSR load_mtx(const char *text) {
    FILE *f = fopen(TMP_MTX, "w");
    if (!f) return (struct CSR){NULL, NULL, NULL};
    fputs(text, f);
    fclose(f);
    struct CSR m = assemble_csr_matrix(TMP_MTX);
    remove(TMP_MTX);
    return m;
}

static void free_csr(struct CSR *m) {
    if (m->row_ptr) vector_free(m->row_ptr);
    if (m->col_ind) vector_free(m->col_ind);
    if (m->val) vector_free(m->val);
}

static void check_csr(const char *text, int rows, const int *rp, int nnz,
                      const int *ci, const float *vv, const char *what) {
    struct CSR m = load_mtx(text);
    int ok = m.row_ptr && m.col_ind && m.val &&
             (int)vector_size(m.row_ptr) == rows + 1 &&
             (int)vector_size(m.col_ind) == nnz &&
             (int)vector_size(m.val) == nnz;
    for (int i = 0; ok && i <= rows; i++) ok = ((int *)m.row_ptr->data)[i] == rp[i];
    for (int i = 0; ok && i < nnz; i++)
        ok = ((int *)m.col_ind->data)[i] == ci[i] &&
             fabsf(((float *)m.val->data)[i] - vv[i]) < 1e-6f;
    check(ok, what);
    free_csr(&m);
}

int main(void) {
    static const struct { const char *name, *text; } bad[] = {
        {"empty file", ""},
        {"missing banner", "not a matrix market file\n2 2 1\n1 1 4.0\n"},
        {"no space after banner tag", "%%MatrixMarketFOO matrix coordinate real general\n2 2 1\n1 1 4.0\n"},
        {"truncated banner", "%%MatrixMarket matrix coordinate real\n2 2 1\n1 1 4.0\n"},
        {"non-matrix object", "%%MatrixMarket vector coordinate real general\n2 2 1\n1 1 4.0\n"},
        {"array format", "%%MatrixMarket matrix array real general\n2 2\n1\n2\n3\n4\n"},
        {"complex field", "%%MatrixMarket matrix coordinate complex general\n3 3 3\n1 1 1 2\n2 2 3 4\n3 3 5 6\n"},
        {"unknown field", "%%MatrixMarket matrix coordinate bogus general\n2 2 1\n1 1 4.0\n"},
        {"EOF after banner", "%%MatrixMarket matrix coordinate real general\n"},
        {"negative rows", "%%MatrixMarket matrix coordinate real general\n-3 3 0\n"},
        {"negative cols", "%%MatrixMarket matrix coordinate real general\n3 -3 0\n"},
        {"negative nnz", "%%MatrixMarket matrix coordinate real general\n3 3 -1\n"},
        {"zero rows", "%%MatrixMarket matrix coordinate real general\n0 3 0\n"},
        {"zero cols", "%%MatrixMarket matrix coordinate real general\n3 0 0\n"},
    };
    printf("mtx banner and dimension validation\n");
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        struct CSR m = load_mtx(bad[i].text);
        check(!m.row_ptr && !m.col_ind && !m.val, bad[i].name);
        free_csr(&m);
    }
    check_csr("%%MatrixMarket matrix coordinate real Symmetric\n3 3 2\n2 1 5.0\n3 2 7.0\n",
              3, (const int[]){0, 1, 3, 4}, 4, (const int[]){1, 0, 2, 1},
              (const float[]){5, 5, 7, 7}, "mixed-case Symmetric");
    check_csr("%%MatrixMarket matrix coordinate PATTERN general\n2 2 2\n1 2\n2 1\n",
              2, (const int[]){0, 1, 2}, 2, (const int[]){1, 0},
              (const float[]){1, 1}, "uppercase PATTERN");
    check_csr("%%MatrixMarket Matrix Coordinate Integer General\n2 2 2\n1 1 3\n2 2 -2\n",
              2, (const int[]){0, 1, 2}, 2, (const int[]){0, 1},
              (const float[]){3, -2}, "mixed-case Integer General");
    check_csr("%%MatrixMarket matrix coordinate real general\n% comment\n2 2 2\n1 1 1.5\n2 2 2.5\n",
              2, (const int[]){0, 1, 2}, 2, (const int[]){0, 1},
              (const float[]){1.5f, 2.5f}, "real general with comment");
    printf("\ntest_mtx_banner: %s  (%d checks, %d failed)\n", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
