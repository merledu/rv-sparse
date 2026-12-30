/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only
 * Portable, checked inspector/executor benchmark. See PERFORMANCE.md. */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "rv_sparse.h"
#include "consume.h"
#ifdef _WIN32
#include <windows.h>
#endif

typedef struct { const char *name; int id; } algorithm;
static const algorithm algorithms[] = {
    {"scalar", 0}, {"rvv", 1}, {"contig", 2}, {"adaptive", 3},
    {"vla-m1", 4}, {"vla-m2", 5}, {"vla-m4", 6}, {"hash", 7},
    {"heap", 8}, {"auto", 9}, {"row-auto", 11}, {"hash-mix", 12},
    {"window", 13}, {"window-rvv", 14}, {"window-asm", 15}, {"span-heap", 16}
};
typedef struct { rvsp_spgemm_descr_t descr; rvsp_csr_matrix_t c;
    void *workspace; size_t bytes; double analysis_s; int values_only; } plan;
static volatile double result_sink;
static uint32_t rng;
static uint32_t next_random(void)
{
    /* Avoid the short low-bit cycles of an LCG when cols is a power of two. */
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    return rng;
}
static uint64_t matrix_signature(uint64_t hash, const rvsp_csr_matrix_t *a)
{
    hash = (hash ^ (uint32_t)a->rows) * UINT64_C(1099511628211);
    hash = (hash ^ (uint32_t)a->cols) * UINT64_C(1099511628211);
    for (int32_t r = 0; r <= a->rows; ++r)
        hash = (hash ^ (uint32_t)a->row_ptr[r]) * UINT64_C(1099511628211);
    for (int32_t p = 0; p < a->nnz; ++p) {
        uint32_t bits; memcpy(&bits, (float *)a->values + p, sizeof(bits));
        hash = (hash ^ (uint32_t)a->col_idx[p]) * UINT64_C(1099511628211);
        hash = (hash ^ bits) * UINT64_C(1099511628211);
    }
    return hash;
}
static double now(void)
{
#ifdef _WIN32
    LARGE_INTEGER t, f; QueryPerformanceCounter(&t); QueryPerformanceFrequency(&f);
    return (double)t.QuadPart / (double)f.QuadPart;
#else
    struct timespec t; if (clock_gettime(CLOCK_MONOTONIC, &t)) exit(1);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
#endif
}
static void require(rvsp_status_t status)
{
    if (status != RVSP_SUCCESS) {
        fprintf(stderr, "benchmark: %s\n", rvsp_status_to_string(status)); exit(1);
    }
}
static void *allocate(size_t n, size_t size)
{
    if (n > SIZE_MAX / size) exit(1);
    void *p = malloc((n ? n : 1) * size);
    if (!p) { fprintf(stderr, "benchmark: allocation failed\n"); exit(1); }
    return p;
}
static int cmp_i32(const void *a, const void *b)
{
    int32_t x = *(const int32_t *)a, y = *(const int32_t *)b;
    return (x > y) - (x < y);
}
static rvsp_csr_matrix_t generate(int32_t rows, int32_t cols, int degree,
                                const char *family, int is_b)
{
    int32_t *length = allocate((size_t)rows, sizeof(int32_t));
    size_t nnz = 0;
    for (int32_t r = 0; r < rows; ++r) {
        int n = degree;
        if (!strcmp(family, "longtail")) n = r == 0 ? (is_b ? cols / 4 : cols) : 1 + r % (is_b ? 32 : 8);
        if (n > cols) n = cols;
        length[r] = n; nnz += (size_t)n;
    }
    if (nnz > INT32_MAX) exit(1);
    rvsp_csr_matrix_t a = {rows, cols, (int32_t)nnz,
        allocate((size_t)rows + 1, sizeof(int32_t)), allocate(nnz, sizeof(int32_t)),
        allocate(nnz, sizeof(float)), RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    int32_t at = 0; a.row_ptr[0] = 0;
    for (int32_t r = 0; r < rows; ++r) {
        int n = length[r]; int32_t *out = a.col_idx + at;
        for (int j = 0; j < n; ++j) {
            int32_t col;
            if (!strcmp(family, "banded")) col = (r + j - n / 2 + cols) % cols;
            else if (!strcmp(family, "blocks")) col = ((r / 8) * (is_b ? 16 : 8) + j) % cols;
            else if (is_b && !strcmp(family, "collision")) col = j * 1024;
            /* Repeated products collapse to a compact shared support crossing
             * the 4096-column boundary, unlike the fragmented wide case. */
            else if (is_b && !strcmp(family, "overlap")) col = 4093 + j;
            /* Equal products in every A row; only the first eighth has a
             * large distinct output. Isolates scratch replication from work
             * imbalance without relying on random collisions. */
            else if (!strcmp(family, "occupancy")) col = is_b ?
                4093 + (r < 8 ? r * n : 0) + j : (r < rows / 8 ? 0 : 64) + j;
            else {
                int duplicate;
                do {
                    col = (int32_t)(next_random() % (uint32_t)cols); duplicate = 0;
                    for (int k = 0; k < j; ++k) if (out[k] == col) duplicate = 1;
                } while (duplicate);
            }
            out[j] = col;
        }
        qsort(out, (size_t)n, sizeof(int32_t), cmp_i32);
        for (int j = 0; j < n; ++j) ((float *)a.values)[at + j] = ((int)(next_random() % 7) - 3) * 0.125f;
        at += n; a.row_ptr[r + 1] = at;
    }
    free(length); return a;
}
static plan prepare(const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b, int id, int threads, int values_only)
{
    plan p; memset(&p, 0, sizeof(p));
    require(rvsp_spgemm_descr_create(&p.descr));
    require(rvsp_spgemm_set_algo(p.descr, (rvsp_spgemm_algo_t)id));
#ifndef RVSP_BENCH_BASELINE
    require(rvsp_spgemm_set_threads(p.descr, threads));
#else
    if (threads != 1) exit(77);
#endif
    int32_t nnz;
    double start = now();
    require(rvsp_spgemm_work_estimation(p.descr, a, b, &p.bytes, &nnz));
    p.analysis_s = now() - start;
    p.c = (rvsp_csr_matrix_t){a->rows, b->cols, nnz,
        allocate((size_t)a->rows + 1, sizeof(int32_t)), allocate((size_t)nnz, sizeof(int32_t)),
        allocate((size_t)nnz, sizeof(float)), RVSP_DTYPE_FP32, RVSP_FORMAT_CSR, 1};
    p.workspace = allocate(p.bytes, 1); p.values_only = values_only;
#ifndef RVSP_BENCH_BASELINE
    if (values_only) require(rvsp_spgemm_bind_output(p.descr, &p.c));
#endif
    return p;
}
static void compute(plan *p, const rvsp_csr_matrix_t *a, const rvsp_csr_matrix_t *b)
{
#ifndef RVSP_BENCH_BASELINE
    if (p->values_only) require(rvsp_spgemm_compute_values_checked(p->descr, a, b, &p->c, p->workspace, p->bytes));
    else require(rvsp_spgemm_compute_checked(p->descr, a, b, &p->c, p->workspace, p->bytes));
#else
    require(rvsp_spgemm_compute(p->descr, a, b, &p->c, p->workspace));
#endif
    if (p->c.nnz) result_sink += ((float *)p->c.values)[p->c.nnz - 1];
    rvsp_bench_consume(p->c.values);
}
static void release(plan *p)
{
    rvsp_spgemm_descr_destroy(p->descr); rvsp_csr_destroy(&p->c); free(p->workspace);
}
/* Query only outside timed segments. Numeric batches observe their final
 * compute; end-to-end queries refer to each freshly computed timed plan. */
static void observed_team(const plan *p, int *planned, int *actual)
{
#ifndef RVSP_BENCH_BASELINE
    rvsp_spgemm_stats_t stats;
    require(rvsp_spgemm_get_stats(p->descr, &stats));
    *planned = stats.planned_threads; *actual = stats.last_threads_used;
#else
    (void)p; *planned = *actual = 1;
#endif
}
static void validate(const rvsp_csr_matrix_t *c, const rvsp_csr_matrix_t *reference)
{
    if (c->nnz != reference->nnz || memcmp(c->row_ptr, reference->row_ptr, ((size_t)c->rows + 1) * sizeof(int32_t)) ||
        memcmp(c->col_idx, reference->col_idx, (size_t)c->nnz * sizeof(int32_t))) {
        fprintf(stderr, "benchmark: STRUCTURE MISMATCH\n"); exit(1);
    }
    for (int32_t p = 0; p < c->nnz; ++p) {
        float got = ((float *)c->values)[p], expected = ((float *)reference->values)[p];
        if (!isfinite(got) || fabsf(got - expected) > 1e-5f + 2e-4f * fabsf(expected)) {
            fprintf(stderr, "benchmark: VALUE MISMATCH\n"); exit(1);
        }
    }
}
static int positive(const char *s)
{
    char *end; long n = strtol(s, &end, 10);
    if (!*s || *end || n < 1 || n > 1000000) { fprintf(stderr, "invalid positive argument: %s\n", s); exit(2); }
    return (int)n;
}
int main(int argc, char **argv)
{
    if (argc == 2 && (!strcmp(argv[1], "--capabilities") || !strcmp(argv[1], "--vector-info"))) {
#ifndef RVSP_BENCH_BASELINE
        rvsp_hardware_info_t hw; require(rvsp_get_hardware_info(&hw));
        if (!strcmp(argv[1], "--vector-info")) {
            char bits[32] = "null";
#if defined(__riscv) && __riscv_xlen == 64
            /* This queries width, never availability. Library HWCAP/policy
             * checks guard the read; callers run correctness before this mode.
             * Numeric CSR encoding permits the application baseline RV64GC. */
            if (hw.rvv_usable) {
                unsigned long bytes;
                __asm__ volatile("csrr %0, 0xc22" : "=r" (bytes));
                if (bytes && bytes <= UINT64_MAX / 8)
                    snprintf(bits, sizeof(bits), "%llu", (unsigned long long)bytes * 8);
            }
#endif
            printf("{\"rvv_usable\":%d,\"vlen_bits\":%s,\"scope\":\"calling thread at query time\"}\n", hw.rvv_usable, bits);
            return 0;
        }
        printf("{\"rvv_compiled\":%d,\"rvv_usable\":%d,\"openmp\":%d,\"max_threads\":%d}\n",
            hw.rvv_compiled, hw.rvv_usable, hw.openmp, hw.max_threads);
#else
        puts("{\"baseline\":true,\"openmp\":false,\"max_threads\":1}");
#endif
        return 0;
    }
    const char *family = "uniform", *name = "scalar", *mode = "numeric";
    int runs = 15, warmup = 3, batch = 20, threads = 1, header = 0;
    uint32_t seed = 42;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--header")) header = 1;
        else if (i + 1 >= argc) return 2;
        else if (!strcmp(argv[i], "--case")) family = argv[++i];
        else if (!strcmp(argv[i], "--algorithm")) name = argv[++i];
        else if (!strcmp(argv[i], "--mode")) mode = argv[++i];
        else if (!strcmp(argv[i], "--runs")) runs = positive(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")) warmup = positive(argv[++i]);
        else if (!strcmp(argv[i], "--batch")) batch = positive(argv[++i]);
        else if (!strcmp(argv[i], "--threads")) threads = positive(argv[++i]);
        else if (!strcmp(argv[i], "--seed")) seed = (uint32_t)positive(argv[++i]);
        else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 2; }
    }
    if (strcmp(mode, "numeric") && strcmp(mode, "values") && strcmp(mode, "end-to-end")) return 2;
#ifdef RVSP_BENCH_BASELINE
    if (!strcmp(mode, "values")) { fprintf(stderr, "SKIP baseline has no explicit values-only binding API\n"); return 77; }
#endif
    int id = -1;
    for (size_t i = 0; i < sizeof(algorithms) / sizeof(algorithms[0]); ++i)
        if (!strcmp(name, algorithms[i].name)) id = algorithms[i].id;
    if (id < 0) return 2;
    rvsp_spgemm_descr_t probe; require(rvsp_spgemm_descr_create(&probe));
    rvsp_status_t available = rvsp_spgemm_set_algo(probe, (rvsp_spgemm_algo_t)id);
    rvsp_spgemm_descr_destroy(probe);
    if (available == RVSP_ERROR_UNSUPPORTED_BACKEND) { fprintf(stderr, "SKIP %s unavailable\n", name); return 77; }
    require(available);
    int32_t m = 256, k = 256, n = 4096; int da = 8, db = 8;
    if (!strcmp(family, "tiny")) { m = k = n = 16; da = db = 1; }
    else if (!strcmp(family, "banded")) { n = 256; da = 9; db = 17; }
    else if (!strcmp(family, "blocks")) { n = 512; da = 8; db = 16; }
    else if (!strcmp(family, "longtail")) { m = 192; n = 2048; }
    else if (!strcmp(family, "hypersparse")) { m = k = 128; n = 1048576; da = 2; db = 4; }
    else if (!strcmp(family, "collision")) { m = k = 128; n = 65536; da = db = 16; }
    else if (!strcmp(family, "wide") || !strcmp(family, "overlap")) {
        m = 256; k = 512; n = 262144; da = 32; db = 64;
    }
    else if (!strcmp(family, "occupancy")) { m = 256; k = 512; n = 262144; da = 8; db = 64; }
    else if (strcmp(family, "uniform")) return 2;
    rng = seed;
    rvsp_csr_matrix_t a = generate(m, k, da, family, 0), b = generate(k, n, db, family, 1), reference;
    uint64_t signature = matrix_signature(matrix_signature(UINT64_C(14695981039346656037), &a), &b);
    require(rvsp_spgemm_csr(&a, &b, &reference, NULL));
    plan p = prepare(&a, &b, id, threads, !strcmp(mode, "values")); compute(&p, &a, &b); validate(&p.c, &reference);
    int64_t *ops = allocate((size_t)m, sizeof(int64_t));
    require(rvsp_spgemm_get_op_counts(p.descr, ops, m));
    int64_t products = 0; for (int32_t r = 0; r < m; ++r) products += ops[r]; free(ops);
    const char *selected = name; size_t retained = 0;
#ifndef RVSP_BENCH_BASELINE
    const rvsp_kernel_info_t *info; const char *reason;
    require(rvsp_spgemm_get_selected_kernel(p.descr, &info, &reason)); selected = info->name;
    rvsp_spgemm_stats_t stats; require(rvsp_spgemm_get_stats(p.descr, &stats)); retained = stats.retained_structure_bytes;
#endif
    if (header) puts("case,algorithm,selected,dtype,threads,planned_threads,actual_threads_last,actual_threads_min,actual_threads_max,rows,k,cols,nnz_a,nnz_b,nnz_c,products,input_signature,analysis_s,workspace_bytes,retained_payload_bytes,mode,batch,run,time_s,correct");
    for (int run = -warmup; run < runs; ++run) {
        double elapsed = 0;
        int planned = 0, actual = 0, actual_min = INT32_MAX, actual_max = 0;
        char min_field[24] = "", max_field[24] = "";
        if (strcmp(mode, "end-to-end")) {
            double start = now();
            for (int repeat = 0; repeat < batch; ++repeat) compute(&p, &a, &b);
            elapsed = now() - start;
            observed_team(&p, &planned, &actual);
        } else {
            for (int repeat = 0; repeat < batch; ++repeat) {
                double start = now();
                plan single = prepare(&a, &b, id, threads, 0); compute(&single, &a, &b);
                double computed = now();
                observed_team(&single, &planned, &actual);
                if (actual < actual_min) actual_min = actual;
                if (actual > actual_max) actual_max = actual;
                validate(&single.c, &reference); /* Every new allocation checked, untimed. */
                double validated = now();
                release(&single);
                elapsed += (computed - start) + (now() - validated);
            }
            snprintf(min_field, sizeof(min_field), "%d", actual_min);
            snprintf(max_field, sizeof(max_field), "%d", actual_max);
        }
        elapsed /= batch;
        validate(&p.c, &reference); /* Untimed, after every sample. */
        if (run >= 0) printf("%s,%s,%s,f32,%d,%d,%d,%s,%s,%d,%d,%d,%d,%d,%d,%lld,%016llx,%.12g,%zu,%zu,%s,%d,%d,%.12g,1\n",
            family, name, selected, threads, planned, actual, min_field, max_field, m, k, n, a.nnz, b.nnz, p.c.nnz,
            (long long)products, (unsigned long long)signature, p.analysis_s, p.bytes, retained, mode, batch, run, elapsed);
    }
    release(&p); rvsp_csr_destroy(&a); rvsp_csr_destroy(&b); rvsp_csr_destroy(&reference);
    return 0;
}
