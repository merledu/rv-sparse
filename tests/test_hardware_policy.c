/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "../src/core/hardware_policy.h"
#include "test_helpers.h"
int main(void)
{
    CHECK(!rvsp_linux_vector_policy_allows(0, 2, 0));
    CHECK(!rvsp_linux_vector_policy_allows(1, 1, 0));
    CHECK(!rvsp_linux_vector_policy_allows(1, 1 | (2 << 2), 0));
    CHECK(rvsp_linux_vector_policy_allows(1, 0, 0));
    CHECK(rvsp_linux_vector_policy_allows(1, 2, 0));
    CHECK(rvsp_linux_vector_policy_allows(1, -1, EINVAL));
    CHECK(rvsp_linux_vector_policy_allows(1, -1, ENOSYS));
    CHECK(!rvsp_linux_vector_policy_allows(1, -1, EPERM));
    CHECK(!rvsp_linux_vector_policy_allows(1, -1, EACCES));
    puts("Linux vector state policy and denied capability queries: PASS");
    return 0;
}
