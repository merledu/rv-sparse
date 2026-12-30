#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Run checked benchmark binaries in randomized blocks; retain raw evidence."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys

CASES = ["tiny", "uniform", "banded", "blocks", "longtail", "hypersparse", "collision", "wide", "overlap", "occupancy"]
ALGORITHMS = ["scalar", "hash", "heap", "row-auto", "auto"]


def command_output(argv):
    try:
        result = subprocess.run(argv, text=True, errors="replace", capture_output=True, check=False, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    # Leading spaces are meaningful in porcelain status (index/worktree XY).
    return result.stdout.rstrip("\r\n") if result.returncode == 0 else None


def git_metadata():
    # Preserve ordinary Git's view. The separate normalized view is useful for
    # Windows CRLF worktrees inspected by WSL Git, and never changes git config.
    normalized_command = ["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false",
                          "status", "--porcelain"]
    revision = command_output(["git", "rev-parse", "HEAD"])
    context_revision = revision
    origin = "git" if revision else "unknown"
    exported = Path(__file__).resolve().parents[1] / "SOURCE_REVISION"
    if exported.exists():
        value = exported.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[0-9a-f]{40}", value): revision, origin = value, "archive_export"
    return {
        "git_revision": revision, "source_revision_origin": origin, "git_context_revision": context_revision,
        "git_status": command_output(["git", "status", "--porcelain"]),
        "git_status_line_endings_normalized": command_output(normalized_command),
        "git_checkout_policy": {
            "core.autocrlf": command_output(["git", "config", "--get", "core.autocrlf"]),
            "core.filemode": command_output(["git", "config", "--get", "core.filemode"]),
            "normalized_status_command": normalized_command,
            "note": "Normalized status ignores line-ending/file-mode differences only; ordinary status is retained.",
        },
    }


def run_suite(args):
    if min(args.runs, args.batch, args.blocks, args.warmup, args.threads) < 1:
        raise ValueError("runs, batch, blocks, warmup and threads must be positive")
    binaries = {}
    for item in args.binary:
        label, sep, filename = item.partition("=")
        if not sep or not label or label in binaries:
            raise ValueError("binary arguments must be unique label=path pairs")
        binaries[label] = Path(filename).resolve(strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "raw.csv"
    if raw_path.exists():
        raise ValueError(f"refusing to replace {raw_path}; choose a new output directory")
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    metadata = {
        "schema": 1, "utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
        "python": sys.version, **git_metadata(),
        "compiler": command_output([args.compiler, "--version"]), "flags": args.flags,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "omp_environment": {k: os.environ.get(k) for k in
                            ["OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES"]},
        "binaries": {label: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                     for label, path in binaries.items()},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "skipped": [], "commands": [],
        "method": "warm-cache batches; randomized process blocks; validation outside numeric timing; no frequency control",
    }
    writer = None
    with raw_path.open("w", newline="", encoding="utf-8") as output:
        for block in range(args.blocks):
            jobs = [(label, case, algorithm, mode) for label in binaries for case in args.cases
                    for algorithm in args.algorithms for mode in args.modes]
            random.Random(args.seed + block).shuffle(jobs)
            for label, case, algorithm, mode in jobs:
                argv = [str(binaries[label]), "--case", case, "--algorithm", algorithm, "--mode", mode,
                        "--runs", str(args.runs), "--batch", str(args.batch), "--warmup", str(args.warmup),
                        "--threads", str(args.threads), "--seed", str(args.seed), "--header"]
                result = subprocess.run(argv, text=True, capture_output=True, check=False)
                metadata["commands"].append({"block": block, "binary_label": label, "argv": argv,
                                             "returncode": result.returncode})
                if result.returncode == 77:
                    metadata["skipped"].append({"binary": label, "case": case, "algorithm": algorithm,
                                                "mode": mode, "reason": result.stderr.strip()})
                    continue
                if result.returncode:
                    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                    raise RuntimeError(f"{argv}:\n{result.stderr}\n{result.stdout}")
                rows = list(csv.DictReader(io.StringIO(result.stdout)))
                if len(rows) != args.runs or any(row.get("correct") != "1" for row in rows):
                    raise RuntimeError("benchmark emitted missing or incorrect samples")
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=["binary_label", "block", "matrix_seed", *rows[0]])
                    writer.writeheader()
                for row in rows:
                    writer.writerow({"binary_label": label, "block": block, "matrix_seed": args.seed, **row})
                output.flush()
                print(f"block {block + 1}/{args.blocks}: {label} {case} {algorithm} {mode}", flush=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if writer is None:
        raise RuntimeError("all configurations were unavailable")
    return raw_path


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--binary", action="append", required=True, help="label=path; repeat for revisions/competitors")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--algorithms", nargs="+", default=ALGORITHMS)
    p.add_argument("--modes", nargs="+", choices=["numeric", "values", "end-to-end"], default=["numeric"])
    p.add_argument("--runs", type=int, default=7)
    p.add_argument("--batch", type=int, default=20)
    p.add_argument("--blocks", type=int, default=3)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--compiler", default="gcc")
    p.add_argument("--flags", default="unspecified; provide the exact build flags")
    return p


if __name__ == "__main__":
    try:
        print(run_suite(parser().parse_args()))
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
