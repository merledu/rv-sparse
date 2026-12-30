#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Measure conversion cost, payload, padding and checked scalar SpMV amortization."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import platform
import random
import statistics
import subprocess
from run_suite import command_output
from summarize_suite import draw_median, percentile


def summarize_formats(rows, replicates=2000):
    groups = {}
    for row in rows:
        if row["correct"] != "1": raise ValueError("incorrect format result")
        groups.setdefault((row["dataset"], row["format"]), []).append(row)
    output, rng = [], random.Random(2026)
    for (dataset, format_name), samples in sorted(groups.items()):
        result = {k: samples[0][k] for k in ["dataset", "format", "rows", "cols", "nnz", "slots", "payload_bytes"]}
        if any(any(row[k] != result[k] for k in result) for row in samples): raise ValueError("format input/storage changed")
        result.update(samples=len(samples), padding_ratio=int(result["slots"]) / max(int(result["nnz"]), 1))
        for metric in ["conversion_s", "spmv_s"]:
            blocks = {}
            for row in samples:
                if row[metric] == "": continue
                value = float(row[metric])
                if not math.isfinite(value) or value < 0 or (metric == "spmv_s" and value == 0): raise ValueError("invalid timing")
                blocks.setdefault(row["block"], []).append(value)
            if blocks:
                data = list(blocks.values()); times = [t for block in data for t in block]
                draws = sorted(draw_median(data, rng) for _ in range(replicates))
                result.update({metric: statistics.median(times), metric + "_ci95_low": percentile(draws, .025), metric + "_ci95_high": percentile(draws, .975)})
            else: result.update({metric: "", metric + "_ci95_low": "", metric + "_ci95_high": ""})
        output.append(result)
    baseline = {r["dataset"]: r["spmv_s"] for r in output if r["format"] == "csr"}
    for row in output:
        row.update(spmv_speedup="", break_even_multiplies="")
        base = baseline.get(row["dataset"])
        if base and row["spmv_s"]:
            row["spmv_speedup"] = base / row["spmv_s"]
            if row["format"] != "csr" and row["spmv_s"] < base:
                row["break_even_multiplies"] = math.ceil(row["conversion_s"] / (base - row["spmv_s"]))
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", type=Path, required=True); p.add_argument("--output", type=Path, required=True)
    p.add_argument("--blocks", type=int, default=3); p.add_argument("--runs", type=int, default=7)
    p.add_argument("--batch", type=int, default=10); p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--flags", required=True); p.add_argument("--compiler", default="gcc")
    args = p.parse_args()
    if min(args.blocks, args.runs, args.batch) < 1 or args.bootstrap < 100: p.error("invalid repetition count")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "raw.csv").exists(): p.error("choose a new output directory")
    binary = args.binary.resolve(strict=True); rows = []
    for block in range(args.blocks):
        result = subprocess.run([str(binary), "--header", "--runs", str(args.runs), "--batch", str(args.batch),
                                 "--seed", str(42 + block)], text=True, capture_output=True, check=True)
        rows.extend({"block": str(block), **row} for row in csv.DictReader(io.StringIO(result.stdout)))
    summary = summarize_formats(rows, args.bootstrap)
    for name, data in [("raw.csv", rows), ("summary.csv", summary)]:
        with (args.output / name).open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    metadata = {"utc": datetime.now(timezone.utc).isoformat(), "platform": platform.platform(), "cpu": platform.processor(),
        "git_revision": command_output(["git", "rev-parse", "HEAD"]), "git_status": command_output(["git", "status", "--porcelain"]),
        "compiler": command_output([args.compiler, "--version"]), "flags": args.flags,
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "method": "randomized format order per process block; warmed allocation/cache; conversion excludes validation/destruction; SpMV includes public validation"}
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(args.output / "summary.csv")


if __name__ == "__main__": main()
