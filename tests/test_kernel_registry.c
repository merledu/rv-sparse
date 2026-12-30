/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include <string.h>
#include "rv_sparse.h"
#include "test_helpers.h"

int main(void)
{
    const char *baseline[] = {"scalar_spa_f32", "rvv_indexed_f32",
                             "rvv_contig_f32", "rvv_adaptive_f32"};
    CHECK(rvsp_spgemm_kernel_count() >= 4);
    for (size_t i = 0; i < rvsp_spgemm_kernel_count(); ++i)
    {
        const rvsp_kernel_info_t *a = rvsp_spgemm_kernel_info(i);
        CHECK(a && a->name && a->isa && a->accumulator);
        if (i < 4) {
            CHECK((int)a->algorithm == (int)i);
            CHECK(strcmp(a->name, baseline[i]) == 0);
        }
        for (size_t j = 0; j < i; ++j) {
            const rvsp_kernel_info_t *b = rvsp_spgemm_kernel_info(j);
            CHECK(a->algorithm != b->algorithm);
            CHECK(strcmp(a->name, b->name) != 0);
        }
    }
    CHECK(!rvsp_spgemm_kernel_info(rvsp_spgemm_kernel_count()));
    CHECK(!rvsp_spgemm_kernel_available((rvsp_spgemm_algo_t)9999));
    rvsp_hardware_info_t hw;
    OK(rvsp_get_hardware_info(&hw));
    CHECK(hw.max_threads >= 1);
    CHECK(!hw.rvv_usable || hw.rvv_compiled);
    rvsp_spgemm_descr_t d;
    OK(rvsp_spgemm_descr_create(&d));
    const rvsp_kernel_info_t *info;
    const char *why;
    OK(rvsp_spgemm_get_selected_kernel(d, &info, &why));
    CHECK(info->algorithm == RVSP_SPGEMM_ALGO_DEFAULT && strlen(why));
    rvsp_spgemm_descr_destroy(d);
    puts("Immutable kernel registry: PASS");
    return 0;
}
