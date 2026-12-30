#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Summarize raw samples with block bootstrap latency/speedup intervals."""
import argparse
import csv
import math
from pathlib import Path
import random
import statistics

GROUP = ["binary_label", "case", "algorithm", "mode", "threads", "matrix_seed", "batch", "dtype"]
SHAPE = ["rows", "k", "cols", "nnz_a", "nnz_b", "nnz_c", "products", "input_signature"]


def percentile(ordered, fraction):
    at = (len(ordered) - 1) * fraction
    lo, hi = math.floor(at), math.ceil(at)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (at - lo)


def blocks_for(rows):
    blocks = {}
    for row in rows:
        value = float(row["time_s"])
        if row["correct"] != "1" or not math.isfinite(value) or value <= 0:
            raise ValueError("incorrect or invalid timing sample")
        blocks.setdefault(row["block"], []).append(value)
    return list(blocks.values())


def draw_median(blocks, rng):
    samples = []
    for _ in blocks:
        selected = rng.choice(blocks)
        samples.extend(rng.choices(selected, k=len(selected)))
    return statistics.median(samples)


def summarize(rows, baseline_label=None, baseline_algorithm="scalar", replicates=2000, seed=2026):
    if replicates < 100:
        raise ValueError("use at least 100 bootstrap replicates")
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in GROUP)
        groups.setdefault(key, []).append(row)
    output = []
    rng = random.Random(seed)
    for key, samples in sorted(groups.items()):
        if len({tuple(row[k] for k in SHAPE) for row in samples}) != 1:
            raise ValueError("matrix structure changed inside one group")
        blocks = blocks_for(samples)
        times = sorted(value for block in blocks for value in block)
        median = statistics.median(times)
        draws = sorted(draw_median(blocks, rng) for _ in range(replicates))
        base_key = list(key)
        base_key[0] = baseline_label or key[0]
        base_key[2] = baseline_algorithm
        baseline = groups.get(tuple(base_key))
        result = dict(zip(GROUP, key))
        result.update({k: samples[0][k] for k in SHAPE})
        result.update(n=len(times), blocks=len(blocks), median_s=median,
                      p05_s=percentile(times, .05), p95_s=percentile(times, .95),
                      latency_ci95_low=percentile(draws, .025), latency_ci95_high=percentile(draws, .975),
                      structural_gflops=2 * int(samples[0]["products"]) / median / 1e9,
                      workspace_bytes=max(int(row["workspace_bytes"]) for row in samples),
                      retained_payload_bytes=max(int(row["retained_payload_bytes"]) for row in samples),
                      analysis_s=statistics.median(float(row["analysis_s"]) for row in samples),
                      selected="|".join(sorted({row["selected"] for row in samples})),
                      speedup="", speedup_ci95_low="", speedup_ci95_high="")
        if baseline:
            if tuple(baseline[0][k] for k in SHAPE) != tuple(samples[0][k] for k in SHAPE):
                raise ValueError("baseline and candidate matrices differ")
            base_blocks = blocks_for(baseline)
            base_median = statistics.median(value for block in base_blocks for value in block)
            if tuple(base_key) == key:
                ratios = [1.0] * replicates
            else:
                ratios = sorted(draw_median(base_blocks, rng) / draw_median(blocks, rng) for _ in range(replicates))
            result.update(speedup=base_median / median,
                          speedup_ci95_low=percentile(ratios, .025),
                          speedup_ci95_high=percentile(ratios, .975))
        output.append(result)
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline-label")
    p.add_argument("--baseline-algorithm", default="scalar")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--fail-regression", type=float, help="optional slowdown fraction, e.g. .10; native controlled runs only")
    args = p.parse_args()
    with args.raw.open(newline="", encoding="utf-8") as source:
        result = summarize(list(csv.DictReader(source)), args.baseline_label, args.baseline_algorithm, args.bootstrap)
    if not result:
        p.error("no samples")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(result[0]))
        writer.writeheader(); writer.writerows(result)
    if args.fail_regression is not None:
        if args.fail_regression < 0:
            p.error("regression fraction must be nonnegative")
        failures = [r for r in result if r["speedup_ci95_high"] != "" and
                    r["speedup_ci95_high"] < 1 / (1 + args.fail_regression)]
        if failures:
            raise SystemExit(f"{len(failures)} statistically supported regressions; see {args.output}")
    print(args.output)


if __name__ == "__main__":
    main()
