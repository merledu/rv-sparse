#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild this report's tables and scaling intervals from retained CSV evidence."""
import csv
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "bench"))
from summarize_suite import blocks_for, draw_median, percentile


def read(path):
    with (HERE / path).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def us(value):
    return f"{float(value) * 1e6:.3f}"


def interval(row):
    return f"{us(row['median_s'])} [{us(row['latency_ci95_low'])}, {us(row['latency_ci95_high'])}]"


def ratio(row):
    return f"{float(row['speedup']):.2f} [{float(row['speedup_ci95_low']):.2f}, {float(row['speedup_ci95_high']):.2f}]"


def main():
    summary = read("spgemm/summary.csv")
    revision = read("spgemm/revision-summary.csv")
    hashes = read("spgemm/hash-summary.csv")
    tuning = read("tuning/summary.csv")
    formats = read("formats/summary.csv")
    raw = []
    for threads in (1, 2, 4, 8):
        raw.extend(read(f"tuning/threads-{threads}/raw.csv"))
    groups = {}
    for row in raw:
        groups.setdefault((row["case"], row["algorithm"], row["threads"]), []).append(row)
    scaling = read("tuning/scaling.csv")
    rng = random.Random(2026)
    for row in scaling:
        key = (row["case"], row["algorithm"])
        source, candidate = groups[(*key, "1")], groups[(*key, row["threads"])]
        fields = ["rows", "k", "cols", "nnz_a", "nnz_b", "nnz_c", "products", "input_signature", "dtype", "mode", "batch", "matrix_seed"]
        if any(len({sample[field] for sample in source + candidate}) != 1 for field in fields):
            raise ValueError("scaling inputs or timing boundaries differ")
        if row["threads"] == "1":
            draws = [1.0] * 2000
        else:
            base, current = blocks_for(source), blocks_for(candidate)
            draws = sorted(draw_median(base, rng) / draw_median(current, rng) for _ in range(2000))
        row["speedup_ci95_low"] = percentile(draws, .025)
        row["speedup_ci95_high"] = percentile(draws, .975)
    with (HERE / "tuning/scaling-ci.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(scaling[0]))
        writer.writeheader(); writer.writerows(scaling)
    cases = sorted({r["case"] for r in revision})
    index = {(r["binary_label"], r["case"], r["algorithm"], r["mode"]): r for r in revision}
    text = ["""# Host performance evidence — 2026-11-28

These are observational **x86-64 host measurements**, not native RVV results or
evidence of industry competitiveness. Baseline library: `60177a5`. Current
library and the common benchmark harness: `6af73ce`. All emitted samples passed
structure/value validation. New algorithms remain explicit overrides and
DEFAULT remains scalar SPA.

## Environment and protocol

Intel Core i7-7820HK, four physical cores/eight logical CPUs exposed through
Microsoft WSL2, Linux 6.6.114.1, GCC 13.3.0, glibc 2.39. Both libraries and
the shared harness used `-O3 -flto -march=native -fopenmp`; library warnings and
language flags were `-Wall -Wextra -Wpedantic -std=c11`. There was no CPU pinning,
frequency control or cache flush. No build/test jobs ran during timing.
Warm allocation/cache state and virtualization limit interpretation. CPU topology
is retained in [topology.txt](topology.txt); exact flags, commands, seed,
binary SHA256 and environment are in each metadata JSON.

The revision suite contains **2,940 validated samples**: 21 per available
case/algorithm/mode group, from three randomized process blocks, seven measured
batches/block, 20 executions/batch and three warmup batches. Seed is 42.
New algorithms and values-only execution are unavailable in the original
binary; 336 unavailable process configurations are recorded as skips, without
timings. The bounded tuning grid adds 1,260 validated samples and the format
suite adds 378. Those later suites ran separately, without competing benchmark
processes. Every sample retains its own timing; no samples were removed.

Tables report median microseconds and **hierarchical bootstrap 95% intervals**
(2,000 replicates, seed 2026, resampling process blocks then samples). Speedup is
baseline median/current median. These intervals describe these samples; they
cannot remove temporal drift, frequency changes, correlated VM noise or dataset
bias. The raw files, all algorithms and p05/p95 are retained below.

`numeric` includes checked API dispatch, scratch initialization, output index
copies and numeric execution, without analysis/allocation. Original numeric
uses its original unsized API. `values` omits index copies after explicit output
binding; the original has no corresponding API. `end-to-end` includes plan
creation, analysis, allocation, execution and release, excluding result
validation. Do not compare different modes as equivalent work. The original
estimator counts columns but fills/sorts them on first compute; the new
estimator retains the complete symbolic structure before compute.

The main suite's metadata preserves WSL Git's original dirty report caused by
the Windows CRLF checkout. Windows Git was clean, and WSL Git with
`-c core.autocrlf=true -c core.filemode=false status --porcelain` was also empty.
There were no uncommitted source edits. Tuning/format metadata uses those
process-local Git settings and records a clean tree. Metadata is retained
unchanged. Original `retained_payload_bytes=0` means unavailable, not zero
memory usage. Logical payload/workspace excludes allocator overhead and peak
symbolic/transient memory; RSS and memory-controller traffic were not measured.

## Workloads

All inputs are deterministic canonical FP32 CSR. Stored numerical zeros are
intentional. P counts structural intermediate products; reported work is
exactly 2P FLOPs. Longtail is synthetic skew, not a real power-law graph.
"""]
    text.append(table(["Case", "M x K x N", "nnz(A)/nnz(B)/nnz(C)", "P"], [
        [case, " x ".join(index[("current", case, "scalar", "numeric")][k] for k in ("rows", "k", "cols")),
         "/".join(index[("current", case, "scalar", "numeric")][k] for k in ("nnz_a", "nnz_b", "nnz_c")),
         index[("current", case, "scalar", "numeric")]["products"]] for case in cases]))
    for mode, title in [("numeric", "Reusable scalar numeric execution"), ("end-to-end", "Scalar end-to-end execution")]:
        text.append(f"\n## {title}\n")
        rows = []
        for case in cases:
            old, new = index[("original", case, "scalar", mode)], index[("current", case, "scalar", mode)]
            rows.append([case, interval(old), interval(new), ratio(new), old["workspace_bytes"] + "/" + new["workspace_bytes"]])
        text.append(table(["Case", "Original us [CI]", "Current us [CI]", "Speedup [CI]", "Scratch bytes old/new"], rows))
    text.append("""
The wide hypersparse case shows the clearest improvement: sparse touched-entry
initialization avoids an N-sized dense sweep, although scalar SPA still reserves
4*N scratch bytes. This is a tiny-output diagnostic, not evidence about all
hypersparse application workloads. The zero-product fast path is tested at
INT32_MAX columns but is not a timed case in this suite.

Tiny numeric execution regresses: the current path performs additional checked
API work and unconditional structure refresh. Their individual costs have not
been isolated. Scalar blocks end-to-end also regresses in these samples. Other
compact cases have lower median revision ratios with broad intervals; report
them as inconclusive/variable rather than guaranteed improvements. Complete
symbolic retention also increases first-analysis work and retained memory.

AUTO selects the same scalar executor on several cases. Timing differences
between those labels are not different mathematical kernels and must not be
marketed as a dispatch optimization. The uncalibrated AUTO heuristic favors
bounded scratch on wide/collision patterns and can select a slower algorithm.
It remains explicit and does not replace DEFAULT.

## Independent mixed-hash experiment

ID 7's multiplicative hash is preserved. ID 12 mixes high bits before masking,
addressing correlated strides at the cost of extra integer instructions.
This comparison uses numeric mode in the current binary, with ID 7 as baseline.
""")
    hr = [r for r in hashes if r["binary_label"] == "current" and r["algorithm"] == "hash-mix" and r["mode"] == "numeric"]
    text.append(table(["Case", "Original hash us", "Mixed hash us [CI]", "Hash/mixed speedup [CI]", "Mixed scratch bytes"], [
        [r["case"], us(index[("current", r["case"], "hash", "numeric")]["median_s"]), interval(r), ratio(r), r["workspace_bytes"]] for r in hr]))
    text.append("""
Mixed hashing improves the adversarial collision case relative to the original
hash, while adding cost on most ordinary cases. It does not establish superiority
over dense SPA. Keep it as an explicit alternative; no published kernel or AUTO
entry was repointed. Heap/row-local/hash scratch can be much smaller than dense
SPA, but the extra comparisons/probes can cost more time on these small inputs.
The full [current-algorithm summary](spgemm/summary.csv) records every result.

## Inspector cost

Analysis is separately timed once per process, before warmups. These medians are
not combined with numeric latency or presented as isolated kernel speedups.
""")
    text.append(table(["Case", "Original scalar analysis us", "Current scalar analysis us", "Current retained payload bytes"], [
        [case, us(index[("original", case, "scalar", "numeric")]["analysis_s"]),
         us(index[("current", case, "scalar", "numeric")]["analysis_s"]),
         index[("current", case, "scalar", "numeric")]["retained_payload_bytes"]] for case in cases]))
    text.append("""
## Requested OpenMP team scaling

The bounded grid measured scalar, mixed hash and AUTO at requested team sizes
1/2/4/8 on uniform, blocks, longtail, hypersparse and collision. All raw files
and configurations are retained. The table shows scalar 1-to-4 scaling through
the four physical cores exposed by the VM. Efficiency is speedup/4. Thread
affinity and hardware utilization were not controlled; the CSV stores requested
team sizes, not actual worker counts. Library tests independently cover reduced
teams. Do not infer memory bandwidth saturation or NUMA behavior from this data.
""")
    sr = [r for r in scaling if r["algorithm"] == "scalar" and r["threads"] == "4"]
    ti = {(r["case"], r["algorithm"], r["threads"]): r for r in tuning}
    text.append(table(["Case", "1 thread us", "4 requested threads us", "Speedup [CI]", "Efficiency", "Scratch bytes 1/4"], [
        [r["case"], us(ti[(r["case"], "scalar", "1")]["median_s"]), us(ti[(r["case"], "scalar", "4")]["median_s"]),
         f"{float(r['median_speedup']):.2f} [{r['speedup_ci95_low']:.2f}, {r['speedup_ci95_high']:.2f}]",
         f"{float(r['parallel_efficiency']):.1%}", ti[(r["case"], "scalar", "1")]["workspace_bytes"] + "/" + ti[(r["case"], "scalar", "4")]["workspace_bytes"]] for r in sr]))
    text.append("""
These are median-ratio scaling estimates with bootstrap intervals computed from
the separate thread-run blocks; sequential collection and VM noise remain
confounders. Small/hypersparse tasks may not amortize OpenMP launch overhead.
The [full scaling intervals](tuning/scaling-ci.csv) include 2/4/8 requested
threads and all three algorithms. Candidate profiles are observations, never
automatically applied. Heavy-row splitting and parallel symbolic analysis are
still absent.

## Conversion, padding and checked scalar SpMV

Each entry has 21 samples across three process blocks, seven measured batches,
10 operations/batch and three warmup batches. Format order is randomized;
the matrices themselves are identical across blocks. Exact CSR round trips and
SpMV reference validation passed. Conversion includes allocation/construction
and excludes validation/destruction. Public SpMV includes format validation;
SELL/ELL validation allocates permutation scratch. CSC has no executor here.
These boundaries measure public API cost rather than isolated raw math loops.
""")
    text.append(table(["Dataset", "Format", "Padding slots/nnz", "Payload bytes", "Conversion us", "SpMV us", "CSR/format ratio"], [
        [r["dataset"], r["format"], f"{float(r['padding_ratio']):.2f}", r["payload_bytes"], us(r["conversion_s"]) if r["conversion_s"] else "-",
         us(r["spmv_s"]) if r["spmv_s"] else "-", f"{float(r['spmv_speedup']):.2f}" if r["spmv_speedup"] else "-"] for r in formats]))
    text.append("""
No alternative format has a lower median public SpMV latency than CSR in this
run, so none has an observed break-even count. BSR4x4 cuts block-dataset logical
payload (36,868 versus 69,636 bytes), but this does not imply faster execution.
Irregular ELL grows to 4,202,516 bytes versus CSR's 77,972; regular padding can
dominate sparse storage. Format latency confidence intervals and complete
padding/storage metrics are in [formats/summary.csv](formats/summary.csv).
No claim about optimized RVV BSR/SELL can be made: those executors are scalar.

## Reproduction and retained artifacts

* [SpGEMM raw samples](spgemm/raw.csv), [metadata](spgemm/metadata.json),
  [current-algorithm summary](spgemm/summary.csv),
  [revision summary](spgemm/revision-summary.csv), [hash comparison](spgemm/hash-summary.csv).
* [Tuning summary](tuning/summary.csv), [scaling medians](tuning/scaling.csv),
  [scaling intervals](tuning/scaling-ci.csv), [candidate profiles](tuning/recommendations.json).
  `tuning/threads-{1,2,4,8}/` retains each raw CSV and metadata JSON.
* [Format raw samples](formats/raw.csv), [metadata](formats/metadata.json),
  [summary](formats/summary.csv).

Follow [bench/PERFORMANCE.md](../../../bench/PERFORMANCE.md) to build the original
and current binaries in separate directories. Metadata contains the exact run
commands. Run the summarizer on each raw CSV, additionally using
`--baseline-label original` for revision comparisons and
`--baseline-algorithm hash` for the hash comparison. Run
`python3 docs/performance/host-2026-11-28/analyze_evidence.py` to regenerate this
report and its scaling intervals. The script checks that scaling inputs match.

## Remaining evidence

Native RVV performance, LMUL/register-pressure tuning on real processors,
hardware counters, medium/large application matrices, representative graph
datasets, peak memory and matched SuiteSparse/GraphBLAS/Eigen/oneMKL comparisons
remain pending. SpMV/SpMM vector correctness passed emulation, but this suite
does not measure their native vector performance. No energy, bandwidth
saturation, reduced-precision arithmetic or production-readiness claim is made.
Use the [native validation handoff](../../native_rvv_validation.md) to collect
platform results before making target-specific performance recommendations.
""")
    (HERE / "report.md").write_text("\n\n".join(text).rstrip() + "\n", encoding="utf-8")
    print(HERE / "report.md")


if __name__ == "__main__":
    main()
