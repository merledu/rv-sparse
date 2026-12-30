/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Native-only performance comparison for independent FP32 SpMM variants. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rv_sparse_ops.h"
#include "consume.h"
#ifdef _WIN32
#include <windows.h>
#endif

static double now(void)
{
#ifdef _WIN32
    LARGE_INTEGER t, f; QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec t; if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(1);
    return (double)t.tv_sec + 1e-9 * t.tv_nsec;
#endif
}
static void require(rvsp_status_t status)
{
    if (status != RVSP_SUCCESS) {
        fprintf(stderr, "%s\n", rvsp_status_to_string(status)); exit(1);
    }
}
static void *allocate(size_t count, size_t element)
{
    if (count > SIZE_MAX / element) exit(1);
    void *p = malloc(count * element); if (!p) exit(1); return p;
}
static int positive(const char *text)
{
    char *end; long n = strtol(text, &end, 10);
    if (!*text || *end || n < 1 || n > 4096) exit(2);
    return (int)n;
}
static int cmp(const void *x, const void *y)
{
    const int32_t a = *(const int32_t *)x, b = *(const int32_t *)y;
    return (a > b) - (a < b);
}
static uint64_t signature(const rvsp_csr_matrix_t *a, const float *b, size_t count, int nrhs)
{
    uint64_t hash = UINT64_C(1469598103934665603);
#define HASH_WORD(word) hash = (hash ^ (uint32_t)(word)) * UINT64_C(1099511628211)
    HASH_WORD(a->rows); HASH_WORD(a->cols); HASH_WORD(nrhs);
    for (int32_t r = 0; r <= a->rows; ++r) { HASH_WORD(a->row_ptr[r]); }
    for (int32_t p = 0; p < a->nnz; ++p) {
        uint32_t bits; memcpy(&bits, (float *)a->values + p, sizeof(bits));
        HASH_WORD(a->col_idx[p]); HASH_WORD(bits);
    }
    for (size_t p = 0; p < count; ++p) { uint32_t bits; memcpy(&bits, b + p, sizeof(bits)); HASH_WORD(bits); }
#undef HASH_WORD
    return hash;
}
static void execute(int variant, const rvsp_csr_matrix_t *a, const float *b,
    size_t ldb, int32_t nrhs, float *c, size_t ldc)
{
    if (variant == 2)
        require(rvsp_spmm_csr_rowpair_f32(a, b, ldb, nrhs, c, ldc, RVSP_BACKEND_RVV_INTRINSICS));
    else require(rvsp_spmm_csr(a, b, ldb, nrhs, c, ldc,
        variant ? RVSP_BACKEND_RVV_INTRINSICS : RVSP_BACKEND_SCALAR));
    rvsp_bench_consume(c);
}
static void validate(const float *out, const float *ref, int rows, int nrhs, size_t ldc)
{
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < nrhs; ++j) {
            const float x = out[(size_t)r * ldc + j], y = ref[(size_t)r * ldc + j];
            if (!isfinite(x) || fabsf(x - y) > 1e-5f + 2e-4f * fabsf(y)) {
                fprintf(stderr, "SpMM reference mismatch\n"); exit(1);
            }
        }
        for (size_t j = (size_t)nrhs; j < ldc; ++j)
            if (out[(size_t)r * ldc + j] != 999) exit(1);
    }
}
int main(int argc, char **argv)
{
    const char *name = "rowpair", *pattern = "paired";
    int runs = 7, batch = 20, rows = 513, nrhs = 137, header = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--header")) { header = 1; continue; }
        if (i + 1 >= argc) return 2;
        if (!strcmp(argv[i], "--variant")) name = argv[++i];
        else if (!strcmp(argv[i], "--pattern")) pattern = argv[++i];
        else if (!strcmp(argv[i], "--runs")) runs = positive(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = positive(argv[++i]);
        else if (!strcmp(argv[i], "--rows")) rows = positive(argv[++i]);
        else if (!strcmp(argv[i], "--nrhs")) nrhs = positive(argv[++i]);
        else return 2;
    }
    const int variant = !strcmp(name, "scalar") ? 0 : !strcmp(name, "rvv") ? 1 : !strcmp(name, "rowpair") ? 2 : -1;
    const int paired = !strcmp(pattern, "paired");
    if (variant < 0 || (!paired && strcmp(pattern, "mixed"))) return 2;
    if (variant && !rvsp_rvv_available()) {
        fprintf(stderr, "SKIP vector SpMM unavailable\n"); return 77;
    }
    const int cols = 2048, fan = 16;
    const size_t ldb = (size_t)nrhs + 3, ldc = (size_t)nrhs + 5;
    rvsp_csr_matrix_t a = {rows, cols, rows * fan,
        allocate((size_t)rows + 1, sizeof(int32_t)), allocate((size_t)rows * fan, sizeof(int32_t)),
        allocate((size_t)rows * fan, sizeof(float)), RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    float *b = allocate((size_t)cols * ldb, sizeof(float));
    float *out = allocate((size_t)rows * ldc, sizeof(float));
    float *ref = allocate((size_t)rows * ldc, sizeof(float));
    for (int r = 0; r < rows; ++r) {
        a.row_ptr[r] = r * fan;
        for (int i = 0; i < fan; ++i)
            a.col_idx[r * fan + i] = ((paired ? r / 2 : r) * 37 + i * 131) % cols;
        qsort(a.col_idx + r * fan, (size_t)fan, sizeof(int32_t), cmp);
        for (int i = 0; i < fan; ++i) ((float *)a.values)[r * fan + i] = (float)((r * 3 + i) % 13 - 6) * .0625f;
    }
    a.row_ptr[rows] = a.nnz;
    for (size_t i = 0; i < (size_t)cols * ldb; ++i) b[i] = (float)((int)(i % 23) - 11) * .0625f;
    for (size_t i = 0; i < (size_t)rows * ldc; ++i) out[i] = ref[i] = 999;
    const uint64_t input_signature = signature(&a, b, (size_t)cols * ldb, nrhs);
    require(rvsp_spmm_csr(&a, b, ldb, nrhs, ref, ldc, RVSP_BACKEND_SCALAR));
    execute(variant, &a, b, ldb, nrhs, out, ldc); validate(out, ref, rows, nrhs, ldc);
    if (header) puts("variant,pattern,dtype,requested_backend,rows,k,nrhs,nnz,rhs_stride,out_stride,batch,run,input_signature,time_s,structural_gflops,correct");
    for (int run = -3; run < runs; ++run) {
        const double start = now();
        for (int i = 0; i < batch; ++i) execute(variant, &a, b, ldb, nrhs, out, ldc);
        const double elapsed = (now() - start) / batch;
        validate(out, ref, rows, nrhs, ldc);
        if (run >= 0) printf("%s,%s,f32,%s,%d,%d,%d,%d,%zu,%zu,%d,%d,%016llx,%.12g,%.12g,1\n",
            name, pattern, variant ? "rvv" : "scalar", rows, cols, nrhs, a.nnz,
            ldb, ldc, batch, run, (unsigned long long)input_signature, elapsed, 2.0 * a.nnz * nrhs / elapsed / 1e9);
    }
    rvsp_csr_destroy(&a); free(b); free(out); free(ref);
    return 0;
}
