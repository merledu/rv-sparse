/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"
int main(void)
{
    const int32_t n = 131072;
    int32_t arp[] = {0, n};
    int32_t *aci = malloc((size_t)n * sizeof(int32_t));
    int32_t *brp = malloc(((size_t)n + 1) * sizeof(int32_t));
    int32_t *bci = calloc((size_t)n, sizeof(int32_t));
    int8_t *av = malloc((size_t)n), *bv = malloc((size_t)n);
    CHECK(aci && brp && bci && av && bv);
    for (int32_t p = 0; p < n; ++p) { aci[p] = p; brp[p] = p; }
    brp[n] = n; memset(av, 0x80, (size_t)n); memset(bv, 0x80, (size_t)n);
    rvsp_csr_matrix_t a = {1, n, n, arp, aci, av, RVSP_DTYPE_INT8, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t b = {n, 1, n, brp, bci, bv, RVSP_DTYPE_INT8, RVSP_FORMAT_CSR, 0};
    rvsp_csr_matrix_t c;
    rvsp_spgemm_options_t opts = {RVSP_BACKEND_SCALAR, RVSP_DTYPE_INT8, RVSP_DTYPE_INT32};
    CHECK(rvsp_spgemm_csr(&a, &b, &c, &opts) == RVSP_ERROR_NUMERIC_OVERFLOW);
    bv[n - 1] = 127; /* Widened sum now fits, despite a near-boundary prefix. */
    OK(rvsp_spgemm_csr(&a, &b, &c, &opts));
    CHECK(c.nnz == 1 && ((int32_t *)c.values)[0] == INT32_MAX - 32639);
    rvsp_csr_destroy(&c);
    free(aci); free(brp); free(bci); free(av); free(bv);
    puts("INT8 widened accumulation and explicit overflow: PASS");
    return 0;
}
