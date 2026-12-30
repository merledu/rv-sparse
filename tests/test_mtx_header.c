/*
 * Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 */

#include <stdio.h>
#include <stdlib.h>

#include "mtx_to_csr_formatter.h"

static int failures;

static void check_matrix(const char *text, int expected_nnz, const int *columns,
                         const float *values) {
  const char *path = "test_mtx_header.tmp";
  FILE *out = fopen(path, "w");
  if (!out || fputs(text, out) == EOF || fclose(out) != 0) {
    perror(path);
    exit(EXIT_FAILURE);
  }

  struct CSR m = assemble_csr_matrix(path);
  remove(path);
  int ok = !m.row_ptr && !m.col_ind && !m.val;
  if (expected_nnz > 0) {
    ok = m.row_ptr && m.col_ind && m.val && vector_size(m.row_ptr) == 3 &&
         vector_size(m.col_ind) == (vec_size_t)expected_nnz &&
         vector_size(m.val) == (vec_size_t)expected_nnz;
    if (ok) {
      const int *rp = m.row_ptr->data;
      ok = rp[0] == 0 && rp[1] == 1 && rp[2] == expected_nnz;
    }
    for (int i = 0; ok && i < expected_nnz; ++i)
      ok = ((int *)m.col_ind->data)[i] == columns[i] &&
           ((float *)m.val->data)[i] == values[i];
  }
  if (!ok) {
    fprintf(stderr, "Unexpected result for:\n%s\n", text);
    ++failures;
  }
  if (m.row_ptr)
    vector_free(m.row_ptr);
  if (m.col_ind)
    vector_free(m.col_ind);
  if (m.val)
    vector_free(m.val);
}

int main(void) {
  const int columns[] = {1, 0};
  check_matrix("%%MatrixMarket matrix coordinate real Symmetric\n"
               "% lower triangle\n2 2 1\n2 1 5\n",
               2, columns, (float[]){5, 5});
  check_matrix("%%MatrixMarket MATRIX Coordinate PATTERN general\n"
               "2 2 2\n1 2\n2 1\n",
               2, columns, (float[]){1, 1});
  check_matrix("%%MatrixMarket matrix coordinate integer general\n"
               "2 2 2\n1 2 -3\n2 1 4\n",
               2, columns, (float[]){-3, 4});

  const char *invalid[] = {
      "",
      "bad banner\n2 2 1\n1 1 4\n",
      "%%MatrixMarket matrix coordinate real unknown\n2 2 1\n1 1 4\n",
      "%%MatrixMarket matrix coordinate real general\n0 2 0\n",
      "%%MatrixMarket vector coordinate real general\n2 2 1\n1 1 4\n",
      "%%MatrixMarket matrix array real general\n2 2 1\n1 1 4\n",
      "%%MatrixMarket matrix coordinate complex general\n2 2 1\n1 1 4 2\n",
      "%%MatrixMarket matrix coordinate real general\n-3 3 0\n",
      "%%MatrixMarket matrix coordinate real general\n2 -1 1\n1 1 4\n",
      "%%MatrixMarket matrix coordinate real general\n2 2 -1\n",
      "%%MatrixMarket matrix coordinate real symmetric\n2 3 1\n1 1 4\n",
  };
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i)
    check_matrix(invalid[i], 0, NULL, NULL);

  return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
