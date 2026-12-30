/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "../src/core/alloc.h"
#include "test_helpers.h"
int main(void)
{
    CHECK(rvsp_alloc_array(SIZE_MAX, sizeof(double)) == NULL);
    CHECK(rvsp_alloc_array((size_t)PTRDIFF_MAX, 2) == NULL);
    CHECK(rvsp_alloc_array(0, SIZE_MAX) == NULL);
    CHECK(rvsp_alloc_array(4, 0) == NULL);
    void *empty = rvsp_alloc_array(0, sizeof(float)); CHECK(empty); free(empty);
    void *small = rvsp_alloc_array(8, sizeof(double)); CHECK(small); free(small);
    puts("Allocation multiplication and maximum C object bounds: PASS"); return 0;
}
