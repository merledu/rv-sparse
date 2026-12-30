#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Bounded algorithm/LMUL/thread search. Recommendations never change kernels."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import subprocess
import sys
from run_suite import run_suite, CASES
from summarize_suite import summarize


def recommendations(rows):
    cases = {}
    for row in rows:
        key = (row["case"], row["dtype"], row["mode"])
        if key not in cases or row["median_s"] < cases[key]["median_s"]:
            cases[key] = row
    return [{"case": case, "dtype": dtype, "mode": mode,
             "algorithm": row["algorithm"], "threads": int(row["threads"]),
             "median_s": row["median_s"], "latency_ci95": [row["latency_ci95_low"], row["latency_ci95_high"]],
             "status": "candidate with smallest measured median; validate on held-out native workloads"}
            for (case, dtype, mode), row in sorted(cases.items())]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--algorithms", nargs="+", default=["scalar", "hash", "heap", "row-auto", "auto", "vla-m1", "vla-m2", "vla-m4"])
    p.add_argument("--candidate-threads", nargs="+", type=int, default=[1, 2, 4])
    p.add_argument("--max-configurations", type=int, default=24)
    p.add_argument("--runs", type=int, default=7)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--compiler", default="gcc")
    p.add_argument("--flags", default="unspecified")
    args = p.parse_args()
    if len(args.algorithms) * len(args.candidate_threads) > args.max_configurations:
        p.error("search exceeds --max-configurations; reduce the grid or explicitly raise the bound")
    if len(set(args.candidate_threads)) != len(args.candidate_threads) or any(t < 1 or t > 1024 for t in args.candidate_threads):
        p.error("candidate thread counts must be unique and in 1..1024")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("output directory must be new or empty")
    args.output.mkdir(parents=True, exist_ok=True)
    binary = args.binary.resolve(strict=True)
    capabilities = json.loads(subprocess.check_output([str(binary), "--capabilities"], text=True))
    all_results, skipped = [], []
    for threads in args.candidate_threads:
        if threads > 1 and not capabilities["openmp"]:
            skipped.append({"threads": threads, "reason": "OpenMP not compiled"}); continue
        settings = argparse.Namespace(binary=[f"current={binary}"], output=args.output / f"threads-{threads}",
            cases=args.cases, algorithms=args.algorithms, modes=["numeric"], runs=args.runs, batch=args.batch,
            blocks=args.blocks, warmup=args.warmup, threads=threads, seed=42, compiler=args.compiler, flags=args.flags)
        raw = run_suite(settings)
        with raw.open(newline="", encoding="utf-8") as source:
            all_results.extend(summarize(list(csv.DictReader(source)), replicates=args.bootstrap))
    if not all_results:
        p.error("no available configurations")
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(all_results[0])); writer.writeheader(); writer.writerows(all_results)
    serial = {(r["case"], r["algorithm"], r["dtype"]): r for r in all_results if r["threads"] == "1"}
    scaling = []
    for row in all_results:
        baseline = serial.get((row["case"], row["algorithm"], row["dtype"]))
        if baseline:
            speedup = baseline["median_s"] / row["median_s"]
            scaling.append({"case": row["case"], "algorithm": row["algorithm"], "threads": row["threads"],
                            "median_speedup": speedup, "parallel_efficiency": speedup / int(row["threads"])})
    if scaling:
        with (args.output / "scaling.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(scaling[0])); writer.writeheader(); writer.writerows(scaling)
    # A small build grid is emitted for separately named build directories. It
    # does not modify source, rewrite a kernel, or claim an unmeasured result.
    build_grid = [{"id": f"vla-min-{threshold}-unroll-{unroll}",
                   "flags": [f"-DRVSP_VLA_MIN={threshold}", f"-DRVSP_SCALAR_UNROLL={unroll}"]}
                  for threshold, unroll in itertools.product([4, 8, 16], [0, 4, 8])]
    profile = {"schema": 1, "capabilities": capabilities, "skipped": skipped,
               "recommendations": recommendations(all_results), "separate_build_grid": build_grid,
               "note": "No AUTO policy or existing kernel is modified. Compile-time grid is proposed, not measured."}
    (args.output / "recommendations.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(args.output / "recommendations.json")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
