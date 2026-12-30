/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Checked conversion/setup cost, padded payload and scalar public SpMV cost. */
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
    if (status != RVSP_SUCCESS) { fprintf(stderr, "%s\n", rvsp_status_to_string(status)); exit(1); }
}
static void *allocate(size_t n, size_t element)
{
    if (n > SIZE_MAX / element) exit(1);
    void *p = malloc((n ? n : 1) * element); if (!p) exit(1); return p;
}
static int cmp(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}
static rvsp_csr_matrix_t generate(int dataset)
{
    int32_t m = 1024, n = dataset == 2 ? 2048 : 1024;
    size_t capacity = (size_t)m * 17 + 512;
    rvsp_csr_matrix_t a = {m, n, 0, allocate((size_t)m + 1, sizeof(int32_t)),
        allocate(capacity, sizeof(int32_t)), allocate(capacity, sizeof(float)),
        RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    a.row_ptr[0] = 0;
    for (int32_t r = 0; r < m; ++r) {
        int count = dataset == 0 ? (r % 17 ? 9 : 0) : dataset == 1 ? 8 : r == 0 ? 512 : r % 19 ? 1 + r % 17 : 0;
        int32_t *columns = a.col_idx + a.nnz;
        for (int j = 0; j < count; ++j) {
            if (dataset == 0) columns[j] = (r + j - 4 + n) % n;
            else if (dataset == 1) columns[j] = (((r / 4 + (j < 4 ? 0 : 7)) % (n / 4)) * 4) + j % 4;
            else columns[j] = (r * 17 + j * 37) % n;
        }
        qsort(columns, (size_t)count, sizeof(int32_t), cmp);
        for (int j = 0; j < count; ++j) ((float *)a.values)[a.nnz + j] = (float)((a.nnz + j) % 7 - 3) * .125f;
        a.nnz += count; a.row_ptr[r + 1] = a.nnz;
    }
    require(rvsp_csr_validate_canonical(&a)); return a;
}
static void compare(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b)
{
    if (a->nnz != b->nnz || memcmp(a->row_ptr, b->row_ptr, ((size_t)a->rows + 1) * sizeof(int32_t)) ||
        memcmp(a->col_idx, b->col_idx, (size_t)a->nnz * sizeof(int32_t)) ||
        memcmp(a->values, b->values, (size_t)a->nnz * sizeof(float))) {
        fprintf(stderr, "format round-trip mismatch\n"); exit(1);
    }
}
static int positive(const char *s)
{
    char *end; long n = strtol(s, &end, 10);
    if (!*s || *end || n < 1 || n > 10000) exit(2);
    return (int)n;
}
int main(int argc, char **argv)
{
    int runs = 7, batch = 10, warmup = 3, header = 0, seed = 42;
    const char *selected = NULL;
    const char *datasets[] = {"banded", "blocks", "irregular"};
    const char *formats[] = {"csr", "csc", "bsr4x4", "sell4-sigma32", "sell8-sigma64", "ell"};
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--header")) header = 1;
        else if (i + 1 >= argc) return 2;
        else if (!strcmp(argv[i], "--runs")) runs = positive(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = positive(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")) warmup = positive(argv[++i]);
        else if (!strcmp(argv[i], "--seed")) seed = positive(argv[++i]);
        else if (!strcmp(argv[i], "--dataset")) selected = argv[++i];
        else return 2;
    }
    if (selected && strcmp(selected, "banded") && strcmp(selected, "blocks") && strcmp(selected, "irregular")) return 2;
    if (header) puts("dataset,format,rows,cols,nnz,slots,payload_bytes,run,conversion_s,spmv_s,correct");
    for (int dataset = 0; dataset < 3; ++dataset) {
        if (selected && strcmp(selected, datasets[dataset])) continue;
        rvsp_csr_matrix_t a = generate(dataset);
        float *x = allocate((size_t)a.cols, sizeof(float)), *y = allocate((size_t)a.rows, sizeof(float));
        float *reference = allocate((size_t)a.rows, sizeof(float));
        for (int32_t c = 0; c < a.cols; ++c) x[c] = (float)(c % 7 - 3) * .25f;
        require(rvsp_spmv_csr(&a, x, reference, RVSP_BACKEND_SCALAR));
        int order[] = {0, 1, 2, 3, 4, 5}; uint32_t state = (uint32_t)seed;
        for (int i = 5; i > 0; --i) {
            state ^= state << 13; state ^= state >> 17; state ^= state << 5;
            int j = (int)(state % (uint32_t)(i + 1)), temp = order[i]; order[i] = order[j]; order[j] = temp;
        }
        for (int f = 0; f < 6; ++f) for (int run = -warmup; run < runs; ++run) {
            int kind = order[f]; rvsp_bsr_matrix_t b = {0}; rvsp_sell_matrix_t s = {0}; rvsp_csc_matrix_t c = {0};
            size_t slots = (size_t)a.nnz, bytes = ((size_t)a.rows + 1 + a.nnz) * 4 + (size_t)a.nnz * 4;
            double start = now();
            if (kind == 1) require(rvsp_csr_to_csc(&a, &c));
            else if (kind == 2) require(rvsp_csr_to_bsr(&a, 4, 4, &b));
            else if (kind == 3 || kind == 4) require(rvsp_csr_to_sell(&a, kind == 3 ? 4 : 8, kind == 3 ? 32 : 64, &s));
            else if (kind == 5) require(rvsp_csr_to_ell(&a, &s));
            double conversion = kind ? now() - start : 0;
            rvsp_csr_matrix_t back = {0};
            if (kind == 1) { require(rvsp_csc_to_csr(&c, &back)); bytes = ((size_t)a.cols + 1 + a.nnz) * 4 + (size_t)a.nnz * 4; }
            else if (kind == 2) {
                require(rvsp_bsr_to_csr(&b, &back)); slots = b.value_count;
                bytes = ((size_t)(a.rows / 4 + (a.rows % 4 != 0)) + 1 + b.nnzb) * 4 + slots * 4 + (slots + 7) / 8;
            } else if (kind >= 3) {
                require(rvsp_sell_to_csr(&s, &back)); slots = s.slot_count;
                bytes = ((size_t)s.nslices + 1) * sizeof(size_t) + (size_t)s.nslices * 4 + (size_t)s.rows * 8 + slots * 8;
            }
            if (kind) compare(&a, &back);
            double mv = 0;
            if (kind != 1) {
                start = now();
                for (int repeat = 0; repeat < batch; ++repeat) {
                    if (kind == 0) require(rvsp_spmv_csr(&a, x, y, RVSP_BACKEND_SCALAR));
                    else if (kind == 2) require(rvsp_spmv_bsr_f32(&b, x, y));
                    else require(rvsp_spmv_sell_f32(&s, x, y));
                    rvsp_bench_consume(y);
                }
                mv = (now() - start) / batch;
                for (int32_t r = 0; r < a.rows; ++r)
                    if (!isfinite(y[r]) || fabsf(y[r] - reference[r]) > 1e-5f + 2e-4f * fabsf(reference[r])) exit(1);
            }
            if (run >= 0) {
                printf("%s,%s,%d,%d,%d,%zu,%zu,%d,%.12g,", datasets[dataset], formats[kind],
                    a.rows, a.cols, a.nnz, slots, bytes, run, conversion);
                if (kind != 1) printf("%.12g", mv);
                puts(",1");
            }
            rvsp_csr_destroy(&back); rvsp_bsr_destroy(&b); rvsp_sell_destroy(&s); rvsp_csc_destroy(&c);
        }
        rvsp_csr_destroy(&a); free(x); free(y); free(reference);
    }
    return 0;
}
