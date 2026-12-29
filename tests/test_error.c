#include <stdio.h>
#include <string.h>
#include "rv_sparse.h"

static int checks = 0;
static int failures = 0;

static void check_string(const char *got, const char *expected,
                         const char *name)
{
    checks++;

    if (got == NULL || strcmp(got, expected) != 0)
    {
        failures++;
        printf("FAIL: %s (got %s, expected %s)\n",
               name, got ? got : "NULL", expected);
    }
}

int main(void)
{
    check_string(rvsp_get_version(), "0.1.0",
                 "version string");

    char expected_version[32];
    snprintf(expected_version, sizeof(expected_version),
             "%d.%d.%d",
             RVSP_VERSION_MAJOR,
             RVSP_VERSION_MINOR,
             RVSP_VERSION_PATCH);

    check_string(rvsp_get_version(), expected_version,
                 "version matches version macros");

    check_string(rvsp_status_to_string(RVSP_SUCCESS),
                 "success", "success status");

    check_string(rvsp_status_to_string(RVSP_ERROR_NULL_POINTER),
                 "null pointer", "null pointer status");

    check_string(rvsp_status_to_string(RVSP_ERROR_INVALID_ARGUMENT),
                 "invalid argument", "invalid argument status");

    check_string(rvsp_status_to_string(RVSP_ERROR_INVALID_CSR),
                 "invalid CSR matrix", "invalid CSR status");

    check_string(rvsp_status_to_string(RVSP_ERROR_UNSUPPORTED_DTYPE),
                 "unsupported data type", "unsupported dtype status");

    check_string(rvsp_status_to_string(RVSP_ERROR_UNSUPPORTED_BACKEND),
                 "unsupported backend", "unsupported backend status");

    check_string(rvsp_status_to_string(RVSP_ERROR_ALLOCATION_FAILED),
                 "allocation failed", "allocation failure status");

    check_string(rvsp_status_to_string((rvsp_status_t)999),
                 "unknown error", "unknown status");

    printf("\ntest_error: %s (%d checks, %d failed)\n",
           failures ? "FAIL" : "PASS", checks, failures);

    return failures ? 1 : 0;
}
