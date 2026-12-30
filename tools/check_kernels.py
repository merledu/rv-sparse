#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Protect published kernel identities and sources; extend the catalog additively."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "kernels" / "catalog.json"


def snapshot(root=ROOT):
    types = (root / "include/rv_sparse_types.h").read_text(encoding="utf-8")
    enum = {name: int(value) for name, value in
            re.findall(r"(RVSP_SPGEMM_ALGO_[A-Z0-9_]+)\s*=\s*(\d+)", types)}
    registry = (root / "src/core/kernel_registry.c").read_text(encoding="utf-8")
    entries = re.findall(r'\{\{(RVSP_SPGEMM_ALGO_\w+),\s*"([^"]+)".*?'
                         r'(RVSP_DTYPE_\w+),\s*"([^"]+)".*?\},\s*(.*?)\},', registry, re.S)
    if len(entries) != registry.count("{{RVSP_SPGEMM_ALGO_") or len(entries) != len(enum):
        raise ValueError("every algorithm must have one explicit stable enum ID and registry entry")
    kernels, names = {}, set()
    for symbol, name, dtype, isa, executor in entries:
        if symbol not in enum or str(enum[symbol]) in kernels or name in names:
            raise ValueError(f"duplicate/reused kernel ID or name: {symbol}/{name}")
        # The two numeric entrypoints define algorithm identity. Workspace
        # queries may evolve independently without replacing a math kernel.
        numeric = ",".join(executor.split(",")[:2])
        kernels[str(enum[symbol])] = dict(enum=symbol, name=name, dtype=dtype, isa=isa,
                                         executor=re.sub(r"\s+", "", numeric))
        names.add(name)
    sources = {}
    for path in sorted((root / "src/kernels").rglob("*")):
        if path.suffix in {".c", ".inc"}:
            # Git may check out CRLF on Windows; protect semantic source bytes
            # with normalized newlines so identical checkouts compare equally.
            data = path.read_text(encoding="utf-8").replace("\r\n", "\n").encode("utf-8")
            sources[path.relative_to(root).as_posix()] = hashlib.sha256(data).hexdigest()
    spmm = {}
    pair = root / "src/core/sparse_ops_pair.c"
    if pair.exists():
        header = (root / "include/rv_sparse_ops.h").read_text(encoding="utf-8")
        ids = {name: int(value) for name, value in
               re.findall(r"(RVSP_SPMM_ALGO_[A-Z0-9_]+)\s*=\s*(\d+)", header)}
        rows = re.findall(r'\{(RVSP_SPMM_ALGO_\w+),\s*"([^"]+)",\s*"([^"]+)",\s*'
                          r'(RVSP_DTYPE_\w+),\s*"([^"]+)"\}', pair.read_text(encoding="utf-8"))
        if len(rows) != len(ids):
            raise ValueError("every SpMM algorithm must have one immutable registry entry")
        for enum_name, name, isa, dtype, executor in rows:
            key = str(ids[enum_name])
            if key in spmm or name in {v["name"] for v in spmm.values()}:
                raise ValueError("duplicate SpMM identity")
            spmm[key] = dict(enum=enum_name, name=name, isa=isa, dtype=dtype, executor=executor)
    return {"schema": 1, "kernels": kernels, "spmm_kernels": spmm, "sources": sources}


def differences(old, current, allow_new=False, allow_fixes=False):
    errors = []
    for key, kernel in old.get("spmm_kernels", {}).items():
        if current.get("spmm_kernels", {}).get(key) != kernel:
            errors.append(f"published SpMM ID {key} was removed, renamed or repointed")
    for key, kernel in old["kernels"].items():
        if current["kernels"].get(key) != kernel:
            errors.append(f"published ID {key} was removed, renamed or repointed")
    for path, digest in old["sources"].items():
        if path not in current["sources"]:
            errors.append(f"protected kernel source removed: {path}")
        elif current["sources"][path] != digest and not allow_fixes:
            errors.append(f"protected kernel source changed: {path}; add a variant or document a correctness fix")
    if not allow_new:
        for key in current.get("spmm_kernels", {}).keys() - old.get("spmm_kernels", {}).keys():
            errors.append(f"new SpMM ID {key}: run --extend after tests")
        for key in current["kernels"].keys() - old["kernels"].keys():
            errors.append(f"new kernel ID {key}: run --extend after tests")
        for path in current["sources"].keys() - old["sources"].keys():
            errors.append(f"new kernel source {path}: run --extend after tests")
    return errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extend", action="store_true", help="append new kernel entries/sources")
    p.add_argument("--accept-correctness-fixes", metavar="REASON", help="explicitly record tested correctness fixes to existing sources")
    args = p.parse_args()
    if args.accept_correctness_fixes and not args.extend:
        p.error("correctness-fix recording requires --extend")
    current = snapshot()
    old = json.loads(LOCK.read_text()) if LOCK.exists() else {"kernels": {}, "sources": {}}
    errors = differences(old, current, args.extend, bool(args.accept_correctness_fixes))
    if errors:
        sys.exit("\n".join(errors))
    if args.extend:
        current["correctness_fixes"] = old.get("correctness_fixes", [])
        changed = [path for path, digest in old["sources"].items() if current["sources"][path] != digest]
        if changed:
            current["correctness_fixes"].append({"reason": args.accept_correctness_fixes, "sources": changed})
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif not LOCK.exists():
        p.error("catalog missing; initialize with --extend")
    print(f"Kernel catalog: {len(current['kernels'])} SpGEMM IDs, "
          f"{len(current.get('spmm_kernels', {}))} SpMM IDs, {len(current['sources'])} protected sources")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        sys.exit(str(error))
