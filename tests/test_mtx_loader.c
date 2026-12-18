/*
 * assemble_csr_matrix() must reject entries outside the size given in the
 * Matrix Market header instead of writing past its row_count buffer.
 */
#include <stdio.h>
#include <stdlib.h>

#include "mtx_to_csr_formatter.h"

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

static const char *write_mtx(const char *name, const char *body)
{
    static char path[256];
    snprintf(path, sizeof(path), "%s/%s", getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp", name);
    FILE *f = fopen(path, "w");
    if (!f)
    {
        perror("fopen");
        exit(1);
    }
    fputs(body, f);
    fclose(f);
    return path;
}

static void expect_rejected(const char *name, const char *body, const char *what)
{
    struct CSR m = assemble_csr_matrix(write_mtx(name, body));
    check(m.row_ptr == NULL && m.col_ind == NULL && m.val == NULL, what);
}

int main(void)
{
    const char *hdr = "%%MatrixMarket matrix coordinate real general\n3 3 2\n";
    char body[256];

    snprintf(body, sizeof(body), "%s1 1 1.0\n9 2 2.0\n", hdr);
    expect_rejected("rvsp_row_too_big.mtx", body, "row above M is rejected");

    snprintf(body, sizeof(body), "%s1 1 1.0\n2 4 2.0\n", hdr);
    expect_rejected("rvsp_col_too_big.mtx", body, "col above N is rejected");

    snprintf(body, sizeof(body), "%s0 1 1.0\n2 2 2.0\n", hdr);
    expect_rejected("rvsp_row_zero.mtx", body, "row 0 is rejected (1-indexed)");

    snprintf(body, sizeof(body), "%s1 1 1.0\n3 3 2.0\n", hdr);
    struct CSR ok = assemble_csr_matrix(write_mtx("rvsp_in_range.mtx", body));
    check(ok.row_ptr != NULL && vector_size(ok.col_ind) == 2, "in-range entries still load");
    if (ok.row_ptr)
    {
        vector_free(ok.row_ptr);
        vector_free(ok.col_ind);
        vector_free(ok.val);
    }

    printf("\ntest_mtx_loader: %s  (%d checks, %d failed)\n", failures ? "FAIL" : "PASS", checks,
           failures);
    return failures ? 1 : 0;
}
