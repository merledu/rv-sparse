/*
 * Copyright (C) 2026 rv-sparse contributors
 *
 * SPDX-License-Identifier: GPL-3.0-only
 *
 * The output matrix may be the same object as one of the inputs.
 */

#include <stdio.h>

#include "rv_sparse.h"

int main(void)
{
    const char *names[] = {"separate C", "C == A", "C == B"};
    int failures = 0;

    for (int i = 0; i < 3; i++)
    {
        /* A = diag(2, 3) and B = diag(5, 7), so A * B = diag(10, 21). */
        int32_t row_ptr[] = {0, 1, 2};
        int32_t col_idx[] = {0, 1};
        float a_values[] = {2, 3};
        float b_values[] = {5, 7};

        rvsp_csr_matrix_t A, B, C;
        rvsp_csr_create(&A, 2, 2, 2, row_ptr, col_idx, a_values, RVSP_DTYPE_FP32);
        rvsp_csr_create(&B, 2, 2, 2, row_ptr, col_idx, b_values, RVSP_DTYPE_FP32);

        rvsp_csr_matrix_t *outputs[] = {&C, &A, &B};
        rvsp_csr_matrix_t *out = outputs[i];

        int ok = 0;
        if (rvsp_spgemm_csr(&A, &B, out, NULL) == RVSP_SUCCESS)
        {
            const float *values = out->values;
            ok = values[0] == 10 && values[1] == 21;
            rvsp_csr_destroy(out);
        }

        printf("  %-10s %s\n", names[i], ok ? "ok" : "FAIL");
        failures += !ok;
    }

    printf("test_spgemm_alias_f32: %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
