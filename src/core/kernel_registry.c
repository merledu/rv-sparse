/* Copyright (C) 2026 rv-sparse contributors
 * SPDX-License-Identifier: GPL-3.0-only */
#include "kernel_registry.h"
#ifdef _OPENMP
#define THREADS 1
#else
#define THREADS 0
#endif

#if RVSP_HAVE_RVV
#define RVV_FN(name) name
#else
#define RVV_FN(name) NULL
#endif

/* Append entries. Never renumber, delete or repoint a published ID/name.
 * The table is immutable: a new contribution cannot replace an existing entry.
 * Keep unavailable kernels queryable so experiment records remain portable. */
static const rvsp_kernel_entry_t kernels[] = {
    {{RVSP_SPGEMM_ALGO_DEFAULT, "scalar_spa_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "dense SPA", 0, THREADS}, rvsp_spgemm_scalar_f32_numeric, NULL, NULL},
    {{RVSP_SPGEMM_ALGO_RVV, "rvv_indexed_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / ei32", 1, THREADS}, RVV_FN(rvsp_spgemm_rvv_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_CONTIG, "rvv_contig_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / contiguous runs", 1, THREADS}, RVV_FN(rvsp_spgemm_contig_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_ADAPTIVE, "rvv_adaptive_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / mixed spans", 1, THREADS}, RVV_FN(rvsp_spgemm_adaptive_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_VLA_M1, "rvv_vla_m1_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / VLA m1 / ei32+ei64", 1, THREADS}, RVV_FN(rvsp_spgemm_vla_m1_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_VLA_M2, "rvv_vla_m2_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / VLA m2 / ei32+ei64", 1, THREADS}, RVV_FN(rvsp_spgemm_vla_m2_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_VLA_M4, "rvv_vla_m4_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "dense SPA / VLA m4 / ei32+ei64", 1, THREADS}, RVV_FN(rvsp_spgemm_vla_m4_f32_numeric), NULL, NULL},
    {{RVSP_SPGEMM_ALGO_HASH, "scalar_hash_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "open-addressed hash / half load", 0, THREADS}, NULL, rvsp_hash_numeric_f32, rvsp_hash_workspace},
    {{RVSP_SPGEMM_ALGO_HEAP, "scalar_heap_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "sorted multiway heap merge", 0, THREADS}, NULL, rvsp_heap_numeric_f32, rvsp_heap_workspace},
    {{RVSP_SPGEMM_ALGO_AUTO, "auto_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "runtime", "deterministic structure heuristic", 0, THREADS}, rvsp_spgemm_scalar_f32_numeric, NULL, NULL},
    {{RVSP_SPGEMM_ALGO_HASH_F64, "scalar_hash_f64", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP64, "scalar", "FP64 open-addressed hash", 0, THREADS}, NULL, rvsp_hash_numeric_f64, rvsp_hash_workspace},
    {{RVSP_SPGEMM_ALGO_ROW_AUTO, "scalar_row_auto_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "row-local heap or hash", 0, THREADS}, NULL, rvsp_row_auto_numeric_f32, rvsp_row_auto_workspace},
    {{RVSP_SPGEMM_ALGO_HASH_MIX, "scalar_hash_mix_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "open-addressed hash / avalanche buckets", 0, THREADS}, NULL, rvsp_hash_mix_numeric_f32, rvsp_hash_workspace},
    {{RVSP_SPGEMM_ALGO_WINDOW, "scalar_window_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "4096-column local SPA / monotone cursors", 0, THREADS}, NULL, rvsp_window_numeric_f32, rvsp_window_workspace},
    {{RVSP_SPGEMM_ALGO_WINDOW_RVV, "rvv_window_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "4096-column local SPA / RVV m1", 1, THREADS}, NULL, RVV_FN(rvsp_window_rvv_numeric_f32), rvsp_window_workspace},
    {{RVSP_SPGEMM_ALGO_WINDOW_ASM, "rvv_window_asm_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "rv64gcv", "4096-column local SPA / explicit RVV asm", 1, THREADS}, NULL, RVV_FN(rvsp_window_asm_numeric_f32), rvsp_window_workspace},
    {{RVSP_SPGEMM_ALGO_SPAN_HEAP, "scalar_span_heap_f32", "SpGEMM", RVSP_FORMAT_CSR,
      RVSP_DTYPE_FP32, "scalar", "row-relative compact SPA or preserved heap", 0, THREADS}, NULL, rvsp_span_heap_numeric_f32, rvsp_span_heap_workspace},
};

size_t rvsp_spgemm_kernel_count(void)
{
    return sizeof(kernels) / sizeof(kernels[0]);
}

const rvsp_kernel_info_t *rvsp_spgemm_kernel_info(size_t index)
{
    return index < rvsp_spgemm_kernel_count() ? &kernels[index].info : NULL;
}

const rvsp_kernel_entry_t *rvsp_kernel_find(rvsp_spgemm_algo_t algo)
{
    for (size_t i = 0; i < rvsp_spgemm_kernel_count(); ++i)
        if (kernels[i].info.algorithm == algo)
            return &kernels[i];
    return NULL;
}

int rvsp_spgemm_kernel_available(rvsp_spgemm_algo_t algo)
{
    const rvsp_kernel_entry_t *entry = rvsp_kernel_find(algo);
    return entry && (entry->numeric || entry->sparse_numeric) &&
           (!entry->sparse_numeric || entry->sparse_workspace) &&
           (!entry->info.requires_rvv || rvsp_rvv_available());
}
