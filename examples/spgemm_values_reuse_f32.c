/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <stdio.h>
#include <stdlib.h>
#include "rv_sparse.h"
#define TRY(call) do { status = (call); if (status != RVSP_SUCCESS) goto cleanup; } while (0)
int main(void)
{
    int32_t arp[] = {0, 2, 3}, aci[] = {0, 2, 1}; float av[] = {1, 2, 3};
    int32_t brp[] = {0, 1, 2, 3}, bci[] = {0, 1, 0}; float bv[] = {4, 5, 6};
    rvsp_csr_matrix_t a = {0}, b = {0}, c = {0}; rvsp_spgemm_descr_t d = NULL;
    void *workspace = NULL; rvsp_status_t status;
    TRY(rvsp_csr_create(&a, 2, 3, 3, arp, aci, av, RVSP_DTYPE_FP32));
    TRY(rvsp_csr_create(&b, 3, 2, 3, brp, bci, bv, RVSP_DTYPE_FP32));
    TRY(rvsp_spgemm_descr_create(&d)); TRY(rvsp_spgemm_set_algo(d, RVSP_SPGEMM_ALGO_AUTO));
    size_t bytes; int32_t nnz;
    TRY(rvsp_spgemm_work_estimation(d, &a, &b, &bytes, &nnz));
    c = (rvsp_csr_matrix_t){2, 2, nnz, NULL, NULL, NULL, RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    c.row_ptr = malloc(3 * sizeof(int32_t)); c.col_idx = malloc((size_t)(nnz ? nnz : 1) * sizeof(int32_t));
    c.values = malloc((size_t)(nnz ? nnz : 1) * sizeof(float)); workspace = malloc(bytes);
    if (!c.row_ptr || !c.col_idx || !c.values || !workspace) { status = RVSP_ERROR_ALLOCATION_FAILED; goto cleanup; }
    TRY(rvsp_spgemm_bind_output(d, &c));
    const rvsp_kernel_info_t *kernel; const char *reason;
    TRY(rvsp_spgemm_get_selected_kernel(d, &kernel, &reason));
    printf("rv-sparse %s: %s (%s)\n", rvsp_get_version(), kernel->name, reason);
    for (int iteration = 0; iteration < 3; ++iteration) {
        TRY(rvsp_spgemm_compute_values_checked(d, &a, &b, &c, workspace, bytes));
        printf("iteration %d: C[0,0]=%g C[1,1]=%g\n", iteration, (double)((float *)c.values)[0], (double)((float *)c.values)[1]);
        av[0] += 1; /* Only values change; patterns and bound indices stay fixed. */
    }
cleanup:
    if (status != RVSP_SUCCESS) fprintf(stderr, "%s\n", rvsp_status_to_string(status));
    rvsp_spgemm_descr_destroy(d); rvsp_csr_destroy(&c); free(workspace);
    rvsp_csr_destroy(&a); rvsp_csr_destroy(&b);
    return status == RVSP_SUCCESS ? 0 : 1;
}
