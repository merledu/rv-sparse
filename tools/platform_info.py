#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Capture a read-only, bounded platform inventory without executing vector probes."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

if sys.version_info < (3, 9): raise SystemExit("platform inventory requires Python 3.9+")

ENVIRONMENT = ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_THREAD_LIMIT", "OMP_PROC_BIND",
               "OMP_PLACES", "GOMP_CPU_AFFINITY", "ASAN_OPTIONS", "QEMU_CPU")
REPO = Path(__file__).resolve().parents[1]


def run_command(argv):
    try:
        result = subprocess.run(argv, cwd=REPO, capture_output=True, text=True, errors="replace", timeout=10, check=False)
        return dict(argv=argv, returncode=result.returncode,
                    stdout=result.stdout[:131072].rstrip("\r\n"), stderr=result.stderr[:32768].rstrip("\r\n"))
    except (OSError, subprocess.TimeoutExpired) as error:
        return dict(argv=argv, returncode=None, error=type(error).__name__, detail=str(error)[:1024])


def read_text(path, limit=1048576):
    try:
        with path.open("rb") as source:
            data = source.read(limit + 1)
        return dict(text=data[:limit].decode("utf-8", errors="replace"), truncated=len(data) > limit)
    except OSError as error:
        return dict(error=type(error).__name__)


def isa_summary(cpuinfo):
    advertised = [line.split(":", 1)[1].strip().lower() for line in cpuinfo.splitlines()
                  if ":" in line and line.split(":", 1)[0].strip().lower() == "isa"]
    groups = [set(value.split("_")[1:]) for value in advertised]
    return dict(harts_with_isa=len(advertised), advertised_isa=sorted(set(advertised)),
                v_advertised_on_all_reported_harts=bool(advertised) and
                all("v" in value.split("_")[0].removeprefix("rv64").removeprefix("rv32") for value in advertised),
                common_named_extensions=sorted(set.intersection(*groups)) if groups else [],
                varying_named_extensions=sorted(set.union(*groups) - set.intersection(*groups)) if groups else [],
                vlen_bits=None, note="Advertised ISA is not OS vector permission or measured VLEN.")


def collect(root=Path("/"), runner=run_command):
    proc = root / "proc"
    cpuinfo = read_text(proc / "cpuinfo")
    commands = {name: runner(argv) for name, argv in {
        "lscpu": ["lscpu"], "topology": ["lscpu", "-p=CPU,CORE,SOCKET"],
        "gcc": ["gcc", "--version"], "clang": ["clang", "--version"],
        "cmake": ["cmake", "--version"], "make": ["make", "--version"],
        "git_revision": ["git", "rev-parse", "HEAD"], "git_status": ["git", "status", "--porcelain"],
        "git_status_normalized": ["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", "status", "--porcelain"],
    }.items()}
    controls = {}
    base = root / "sys/devices/system/cpu"
    for policy in sorted((base / "cpufreq").glob("policy*"))[:128]:
        for name in ("affected_cpus", "scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq"):
            controls[str(policy.relative_to(root) / name)] = read_text(policy / name, 4096)
    for index in sorted((base / "cpu0/cache").glob("index*"))[:16]:
        for name in ("level", "type", "size", "shared_cpu_list", "coherency_line_size"):
            controls[str(index.relative_to(root) / name)] = read_text(index / name, 4096)
    for zone in sorted((root / "sys/class/thermal").glob("thermal_zone*"))[:32]:
        for name in ("type", "temp"):
            controls[str(zone.relative_to(root) / name)] = read_text(zone / name, 4096)
    revision = commands["git_revision"].get("stdout") if commands["git_revision"].get("returncode") == 0 else None
    origin = "git" if revision else "unknown"
    exported = read_text(REPO / "SOURCE_REVISION", 4096).get("text", "").strip()
    git_context_revision = revision
    if re.fullmatch(r"[0-9a-f]{40}", exported): revision, origin = exported, "archive_export"
    fingerprint = hashlib.sha256()
    source_files = [path for name in ("src", "include", "tools", "bench", "tests", "platforms")
                    for path in (REPO / name).rglob("*") if path.is_file() and path.suffix in {".c", ".inc", ".h", ".py", ".json"}]
    source_files = [p for p in source_files if "results" not in p.relative_to(REPO).parts]
    source_files += [REPO / name for name in ("Makefile", "CMakeLists.txt", "kernels/catalog.json") if (REPO / name).is_file()]
    # WindowsPath sorts case-insensitively; PosixPath does not. Hash the same
    # case-sensitive POSIX relative-name order on every host.
    for path in sorted(source_files, key=lambda p: p.relative_to(REPO).as_posix()):
        fingerprint.update(path.relative_to(REPO).as_posix().encode() + b"\0")
        fingerprint.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    uname = platform.uname()
    return dict(schema=1, utc=datetime.now(timezone.utc).isoformat(),
                system=uname.system, release=uname.release, kernel_version=uname.version, machine=uname.machine,
                python=platform.python_version(), logical_cpus=os.cpu_count(),
                source_revision=revision, source_revision_origin=origin, git_context_revision=git_context_revision,
                source_tree_sha256=fingerprint.hexdigest(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                cpuinfo=cpuinfo, isa=isa_summary(cpuinfo.get("text", "")),
                meminfo=read_text(proc / "meminfo", 65536), commands=commands, controls=controls,
                environment={key: os.environ.get(key) for key in ENVIRONMENT},
                note="Read-only observation; no sudo, governor/affinity changes, package installs or vector instructions. "
                     "Firmware/lscpu topology can be inconsistent; configured thread grids remain explicit.")


def save(output, report):
    output.mkdir(parents=True, exist_ok=False)
    (output / "platform.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [f"{report['system']} {report['release']} / {report['machine']}",
             f"Logical CPUs: {report['logical_cpus']}; affinity: {report['affinity']}",
             "VLEN: unknown (not probed); ISA/OS availability checked separately."]
    for name, result in report["commands"].items():
        lines += ["", "--- " + name + " ---", result.get("stdout", result.get("detail", "")), result.get("stderr", "")]
    lines += ["", "--- cpuinfo ---", report["cpuinfo"].get("text", "unavailable"),
              "--- meminfo ---", report["meminfo"].get("text", "unavailable")]
    (output / "platform.txt").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    args = parser.parse_args()
    if args.output.exists(): parser.error("output already exists; choose a new directory")
    report = collect()
    save(args.output, report)
    print(f"{report['machine']}: {report['logical_cpus']} logical CPUs; VLEN unknown; saved {args.output / 'platform.txt'}")


if __name__ == "__main__": main()
