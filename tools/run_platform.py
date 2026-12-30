#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Native profile-driven checks and benchmarks; preserve evidence and failure bundles."""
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
import shutil
import statistics
import subprocess
import sys
import tarfile

if sys.version_info < (3, 9): raise SystemExit("platform runner requires Python 3.9+")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from run_suite import CASES
from summarize_suite import blocks_for, draw_median, percentile
from platform_info import collect, save
from verify_platform_bundle import BundleError, verify_bundle

ALGORITHMS = {"scalar", "rvv", "contig", "adaptive", "vla-m1", "vla-m2", "vla-m4",
              "hash", "hash-mix", "heap", "row-auto", "auto", "window", "window-rvv", "window-asm", "span-heap"}


def positive(value, maximum=1024):
    return type(value) is int and 1 <= value <= maximum


def load_profile(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    allowed = {"schema", "id", "description", "system", "machine", "compilers", "rvv", "openmp",
               "scalar_isa", "vector_isa", "threads", "build_jobs", "environment", "benchmark", "reported_hardware"}
    if not isinstance(data, dict) or set(data) - allowed or type(data.get("schema")) is not int or data["schema"] != 1:
        raise ValueError("unsupported profile schema or unknown profile keys")
    for key in ("id", "description", "system", "machine", "scalar_isa", "vector_isa"):
        if not isinstance(data.get(key), str) or not data[key]: raise ValueError(f"invalid {key}")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", data["id"]): raise ValueError("invalid profile id")
    if not isinstance(data.get("compilers"), list) or not data["compilers"] or not all(isinstance(x, str) and x for x in data["compilers"]):
        raise ValueError("profile requires compiler names")
    if type(data.get("rvv")) is not bool or type(data.get("openmp")) is not bool:
        raise ValueError("rvv/openmp must be booleans")
    threads = data.get("threads", [])
    if not isinstance(threads, list) or not threads or not all(positive(x) for x in threads) or threads[0] != 1 or len(set(threads)) != len(threads):
        raise ValueError("threads must be unique positive integers starting with 1")
    if not data["openmp"] and threads != [1]: raise ValueError("serial profile requires threads=[1]")
    if not positive(data.get("build_jobs"), 128): raise ValueError("invalid build_jobs")
    if not re.fullmatch(r"rv64[a-z0-9_]+", data["scalar_isa"]) or "v" in data["scalar_isa"].split("_")[0][4:]:
        raise ValueError("scalar ISA must be an RV64 baseline without V (used only for RISC-V builds)")
    if data["rvv"]:
        if data["machine"] != "riscv64": raise ValueError("RVV profile must require riscv64")
        if not re.fullmatch(r"rv64[a-z0-9_]+", data["vector_isa"]) or "v" not in data["vector_isa"].split("_")[0][4:]:
            raise ValueError("vector ISA must include standard V")
    env = data.get("environment", {})
    if not isinstance(env, dict) or set(env) - {"OMP_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES"} or any(not isinstance(v, str) for v in env.values()):
        raise ValueError("only process-local OpenMP settings are accepted")
    bench = data.get("benchmark", {})
    keys = {"cases", "algorithms", "modes", "scaling_algorithms", "scaling_cases", "rhs_widths", "runs", "blocks", "batch", "warmup"}
    if not isinstance(bench, dict) or set(bench) != keys: raise ValueError("benchmark keys must match schema 1")
    for key, choices in (("cases", set(CASES)), ("scaling_cases", set(CASES)),
                         ("algorithms", ALGORITHMS), ("scaling_algorithms", ALGORITHMS),
                         ("modes", {"numeric", "values", "end-to-end"})):
        values = bench[key]
        if not isinstance(values, list) or not values or any(not isinstance(x, str) or x not in choices for x in values) or len(set(values)) != len(values):
            raise ValueError(f"invalid benchmark {key}")
    for key in ("runs", "blocks", "batch", "warmup"):
        if not positive(bench[key], 10000): raise ValueError(f"invalid {key}")
    if bench["blocks"] < 2 or bench["runs"] < 2: raise ValueError("use at least two blocks/runs")
    if not isinstance(bench["rhs_widths"], list) or not bench["rhs_widths"] or not all(positive(x, 4096) for x in bench["rhs_widths"]) or len(set(bench["rhs_widths"])) != len(bench["rhs_widths"]):
        raise ValueError("invalid rhs_widths")
    if len(bench["scaling_algorithms"]) * len(threads) > 64: raise ValueError("scaling grid exceeds 64 configurations")
    return data


def configure_command(profile, compiler, build, sanitizers=False):
    return ["cmake", "-G", "Unix Makefiles", "-S", str(ROOT), "-B", str(build), f"-DCMAKE_C_COMPILER={compiler}",
            "-DCMAKE_BUILD_TYPE=" + ("Debug" if sanitizers else "Release"),
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", "-DBUILD_TESTING=ON",
            "-DPython3_EXECUTABLE=" + sys.executable,
            "-DRVSP_ENABLE_RVV=" + ("ON" if profile["rvv"] else "OFF"),
            "-DRVSP_OPENMP=" + ("ON" if profile["openmp"] and not sanitizers else "OFF"),
            "-DRVSP_SANITIZERS=" + ("ON" if sanitizers else "OFF"), "-DRVSP_ASSUME_RVV=OFF",
            "-DRVSP_SCALAR_ISA=" + profile["scalar_isa"], "-DRVSP_VECTOR_ISA=" + profile["vector_isa"]]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as source: return list(csv.DictReader(source))


def write_csv(path, rows):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def scaling_report(paths, output):
    groups = {}
    for path in paths:
        for row in read_csv(path):
            groups.setdefault((row["case"], row["algorithm"], row["threads"]), []).append(row)
    rows, rng = [], random.Random(2026)
    for (case, algorithm, threads), samples in sorted(groups.items()):
        baseline = groups.get((case, algorithm, "1"))
        if not baseline: raise ValueError("scaling requires a serial baseline")
        for key in ("input_signature", "products", "dtype", "matrix_seed", "batch", "mode"):
            if len({r[key] for r in baseline + samples}) != 1: raise ValueError("scaling inputs differ")
        base, current = blocks_for(baseline), blocks_for(samples)
        ratio = statistics.median(x for b in base for x in b) / statistics.median(x for b in current for x in b)
        draws = [1.0] * 2000 if threads == "1" else sorted(draw_median(base, rng) / draw_median(current, rng) for _ in range(2000))
        observed = sorted({int(r["actual_threads_last"]) for r in samples})
        planned = sorted({int(r["planned_threads"]) for r in samples})
        matched = observed == planned == [int(threads)]
        workspace = {int(r["workspace_bytes"]) for r in samples}
        serial_workspace = {int(r["workspace_bytes"]) for r in baseline}
        if len(workspace) != 1 or len(serial_workspace) != 1 or min(workspace | serial_workspace) <= 0:
            raise ValueError("scaling workspace must be positive and stable within each team")
        scratch, serial_scratch = workspace.pop(), serial_workspace.pop()
        rows.append(dict(case=case, algorithm=algorithm, requested_threads=threads,
                         observed_last_teams="|".join(map(str, observed)), planned_teams="|".join(map(str, planned)),
                         median_speedup=ratio, ci95_low=percentile(draws, .025), ci95_high=percentile(draws, .975),
                         efficiency=ratio / int(threads) if matched else "",
                         workspace_bytes=scratch, serial_workspace_bytes=serial_scratch,
                         workspace_growth=scratch / serial_scratch,
                         team_status="last_observations_match_requested" if matched else "mismatch_efficiency_unreported",
                         observation_limit="Numeric batches observe only their final call; uncontrolled temporal drift remains."))
    write_csv(output, rows)


class RunFailure(RuntimeError): pass


class Session:
    def __init__(self, output, environment, profile):
        self.output, self.environment = output, environment
        self.manifest = dict(schema=1, utc=datetime.now(timezone.utc).isoformat(), status="running", profile=profile,
                             commands=[], skipped=[], process_environment={k: environment.get(k) for k in
                             ("OMP_NUM_THREADS", "OMP_DYNAMIC", "OMP_THREAD_LIMIT", "OMP_PROC_BIND", "OMP_PLACES", "ASAN_OPTIONS")})
        (output / "logs").mkdir()

    def persist(self):
        (self.output / "manifest.json").write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8")

    def step(self, name, argv, acceptable=(0,), environment=None):
        log = self.output / "logs" / (name + ".txt")
        print(name, flush=True)
        with log.open("w", encoding="utf-8") as output:
            try:
                code = subprocess.run(list(map(str, argv)), cwd=ROOT, env=environment or self.environment,
                                      stdout=output, stderr=subprocess.STDOUT, check=False).returncode
            except OSError as error:
                output.write(str(error) + "\n"); code = 127
        self.manifest["commands"].append(dict(name=name, argv=list(map(str, argv)), returncode=code, log=log.relative_to(self.output).as_posix()))
        self.persist()
        if code not in acceptable: raise RunFailure(f"{name} failed ({code}); see {log}")
        return code, log

    def archive(self):
        self.persist()
        evidence = sorted((p for p in self.output.rglob("*") if p.is_file() and "build" not in p.relative_to(self.output).parts),
                          key=lambda p: p.relative_to(self.output).as_posix())
        self.manifest["files"] = {p.relative_to(self.output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in evidence if p.relative_to(self.output).as_posix() != "manifest.json"}
        self.persist()
        archive = self.output.parent / (self.output.name + ".tar.gz")
        with tarfile.open(archive, "x:gz") as bundle:
            for path in evidence: bundle.add(path, arcname=(Path(self.output.name) / path.relative_to(self.output)).as_posix(), recursive=False)
        verified = verify_bundle(archive, allow_failed=True)
        with archive.with_name(archive.name + ".sha256").open("x", encoding="ascii", newline="\n") as checksum:
            checksum.write(verified["archive_sha256"] + "  " + archive.name + "\n")
        return archive


def rowpair_suite(session, binary, widths, runs, blocks, batch, quick):
    samples = []
    for block in range(blocks):
        jobs = [(v, p, n) for v in ("scalar", "rvv", "rowpair") for p in ("paired", "mixed") for n in widths]
        random.Random(42 + block).shuffle(jobs)
        for variant, pattern, width in jobs:
            name = f"rowpair-{block}-{variant}-{pattern}-{width}"
            code, log = session.step(name, [binary, "--header", "--variant", variant, "--pattern", pattern,
                                           "--nrhs", str(width), "--rows", "33" if quick else "513",
                                           "--runs", str(runs), "--batch", str(batch)], acceptable=(0, 77))
            if code == 77:
                session.manifest["skipped"].append(dict(name=name, reason=log.read_text(encoding="utf-8"))); continue
            rows = list(csv.DictReader(io.StringIO(log.read_text(encoding="utf-8"))))
            if len(rows) != runs or any(r.get("correct") != "1" for r in rows): raise RunFailure("invalid rowpair samples")
            samples.extend(dict(block=str(block), **row) for row in rows)
    write_csv(session.output / "rowpair/raw.csv", samples)
    groups = {}
    for row in samples: groups.setdefault((row["variant"], row["pattern"], row["nrhs"]), []).append(row)
    summary, rng = [], random.Random(2026)
    for (variant, pattern, width), rows in sorted(groups.items()):
        base = groups.get(("scalar", pattern, width))
        if not base: raise RunFailure("rowpair baseline absent")
        shape = ("input_signature", "rows", "k", "nnz", "rhs_stride", "out_stride", "batch", "dtype")
        if any(len({r[key] for r in rows + base}) != 1 for key in shape): raise RunFailure("rowpair inputs differ")
        data, reference = blocks_for(rows), blocks_for(base)
        med = statistics.median(x for b in data for x in b)
        draws = sorted(draw_median(data, rng) for _ in range(2000))
        ratios = [1.] * 2000 if variant == "scalar" else sorted(draw_median(reference, rng) / draw_median(data, rng) for _ in range(2000))
        summary.append(dict(variant=variant, pattern=pattern, nrhs=width, samples=len(rows), median_s=med,
                            ci95_low=percentile(draws, .025), ci95_high=percentile(draws, .975),
                            speedup=statistics.median(x for b in reference for x in b) / med,
                            speedup_ci95_low=percentile(ratios, .025), speedup_ci95_high=percentile(ratios, .975)))
    write_csv(session.output / "rowpair/summary.csv", summary)


def execute(args, profile):
    output = args.output.resolve()
    if output == ROOT or ROOT.is_relative_to(output) or (output.is_relative_to(ROOT) and output.relative_to(ROOT).parts[0] != "build"):
        raise ValueError("use an output under build/ or outside the checkout; source directories are not build trees")
    if any(p.exists() for p in (output, output.with_name(output.name + ".tar.gz"), output.with_name(output.name + ".tar.gz.sha256"))):
        raise ValueError("choose a new output directory, archive and checksum name")
    if platform.system() != profile["system"] or profile["machine"] not in ("any", platform.machine()):
        raise ValueError("this is a native profile for " + profile["system"] + "/" + profile["machine"] + "; use --plan to inspect elsewhere")
    compiler = args.compiler or profile["compilers"][0]
    if compiler not in profile["compilers"]: raise ValueError("compiler must be listed in profile")
    threads = args.threads or profile["threads"]
    if not threads or threads[0] != 1 or len(set(threads)) != len(threads) or not all(positive(x) for x in threads): raise ValueError("invalid thread grid")
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    if max(threads) > available: raise ValueError("thread grid exceeds available CPU affinity; pass --threads 1 ... explicitly")
    if not profile["openmp"] and threads != [1]: raise ValueError("serial profile requires one thread")
    if len(threads) * len(profile["benchmark"]["scaling_algorithms"]) > 64: raise ValueError("scaling grid exceeds 64 configurations")
    output.mkdir(parents=True)
    env = dict(os.environ, **profile.get("environment", {}), OMP_THREAD_LIMIT=str(max(threads)), OMP_NUM_THREADS=str(max(threads)))
    session = Session(output, env, profile)
    session.manifest.update(mode=args.mode, quick=args.quick, compiler=compiler, threads=threads,
                            execution="native requested; no emulator/toolchain file supplied", sanitizers=args.sanitizers)
    try:
        initial_inventory = collect()
        save(output / "platform", initial_inventory)
        session.manifest.update(source_revision=initial_inventory.get("source_revision"),
                                source_tree_sha256=initial_inventory.get("source_tree_sha256"))
        (output / "resolved-profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        session.step("kernel-catalog", [sys.executable, ROOT / "tools/check_kernels.py"])
        session.step("compiler-version", [compiler, "--version"])
        build = output / "build/release"
        session.step("configure", configure_command(profile, compiler, build))
        session.step("build", ["cmake", "--build", build, "-j", str(args.jobs or profile["build_jobs"])])
        config = output / "configuration"; config.mkdir()
        for name in ("CMakeCache.txt", "compile_commands.json"):
            if (build / name).exists(): shutil.copyfile(build / name, config / name)
        binary = build / "rvsp_bench"
        _, caplog = session.step("capabilities", [binary, "--capabilities"])
        caps = json.loads(caplog.read_text(encoding="utf-8")); session.manifest["capabilities"] = caps
        session.step("correctness", ["ctest", "--test-dir", build, "--output-on-failure", "-j1"])
        if profile["rvv"] and not (caps.get("rvv_compiled") and caps.get("rvv_usable")):
            raise RunFailure("RVV profile requires compiled and OS-usable V; vector benchmarks blocked")
        if profile["rvv"]:
            _, vector_log = session.step("vector-info", [binary, "--vector-info"])
            session.manifest["vector_info"] = json.loads(vector_log.read_text(encoding="utf-8"))
        if profile["openmp"] and not caps.get("openmp"): raise RunFailure("OpenMP profile did not produce OpenMP library")
        if profile["openmp"]:
            for limit, name in ((1, "serial-team"), (2, "reduced-teams")):
                limited = dict(env, OMP_THREAD_LIMIT=str(limit))
                session.step(name, ["ctest", "--test-dir", build, "--output-on-failure", "-j1", "-R",
                                    "^(test_parallel|test_partition_workspace)$"], environment=limited)
        if profile["rvv"] and shutil.which("objdump"):
            session.step("assembly", [sys.executable, ROOT / "tools/check_rvv_assembly.py", build, "--objdump", "objdump"])
            for name in ("spgemm/accum_window_rvv_f32", "spgemm/accum_window_asm_f32", "level2/spmm_pair_rvv_f32"):
                obj = build / "CMakeFiles/rvsparse_rvv.dir/src/kernels" / (name + ".c.o")
                session.step("disassembly-" + Path(name).name, ["objdump", "-dr", obj])
        elif profile["rvv"]:
            session.manifest["skipped"].append(dict(name="assembly", reason="objdump unavailable"))
        if args.sanitizers:
            debug = output / "build/sanitizers"
            session.step("configure-sanitizers", configure_command(profile, compiler, debug, True))
            session.step("build-sanitizers", ["cmake", "--build", debug, "-j", str(args.jobs or profile["build_jobs"])])
            session.step("sanitizers", ["ctest", "--test-dir", debug, "--output-on-failure", "-j1"], environment=dict(env, ASAN_OPTIONS="detect_leaks=1"))
        session.manifest["binary_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (binary, build / "rvsp_formats_bench", build / "rvsp_rowpair_bench")}
        if args.mode == "all":
            b = profile["benchmark"]
            runs, blocks, batch, warmup = (2, 2, 2, 1) if args.quick else (b["runs"], b["blocks"], b["batch"], b["warmup"])
            cases = ["tiny", "wide", "overlap", "occupancy"] if args.quick else b["cases"]
            flags = "See configuration/compile_commands.json and CMakeCache.txt; Release -O3 -DNDEBUG; mixed-ISA -fno-lto when RVV enabled"
            common = ["--runs", str(runs), "--blocks", str(blocks), "--batch", str(batch), "--warmup", str(warmup), "--compiler", compiler, "--flags", flags]
            def suite(name, algorithms, selected_cases, count):
                destination = output / name
                session.step(name.replace("/", "-"), [sys.executable, ROOT / "bench/run_suite.py", "--binary", f"native={binary}",
                    "--output", destination, "--cases", *selected_cases, "--algorithms", *algorithms,
                    "--modes", *(b["modes"] if name == "spgemm" else ["numeric"]), "--threads", str(count), *common])
                session.step(name.replace("/", "-") + "-summary", [sys.executable, ROOT / "bench/summarize_suite.py", destination / "raw.csv", "--output", destination / "summary.csv"])
                return destination / "raw.csv"
            suite("spgemm", b["algorithms"], cases, 1)
            scaling = [suite(f"scaling/threads-{n}", b["scaling_algorithms"], ["wide", "overlap", "occupancy"] if args.quick else b["scaling_cases"], n)
                       for n in (threads[:2] if args.quick else threads)]
            scaling_report(scaling, output / "scaling/summary.csv")
            session.step("formats", [sys.executable, ROOT / "bench/run_formats.py", "--binary", build / "rvsp_formats_bench",
                "--output", output / "formats", "--blocks", str(blocks), "--runs", str(runs), "--batch", str(batch), "--compiler", compiler, "--flags", flags])
            rowpair_suite(session, build / "rvsp_rowpair_bench", b["rhs_widths"][:1] if args.quick else b["rhs_widths"], runs, blocks, batch, args.quick)
        final_inventory = collect()
        save(output / "platform-after", final_inventory)
        if final_inventory.get("source_tree_sha256") != initial_inventory.get("source_tree_sha256"):
            raise RunFailure("source inputs changed during the run; preserve this evidence and rerun from a frozen tree")
        for name, digest in session.manifest["binary_sha256"].items():
            if hashlib.sha256((build / name).read_bytes()).hexdigest() != digest:
                raise RunFailure("benchmark binary changed during the run")
        session.manifest["status"] = "passed"
    except (Exception, KeyboardInterrupt) as error:
        session.manifest.update(status="failed", error=str(error)); print(str(error), file=sys.stderr)
    try: archive = session.archive()
    except (BundleError, OSError, tarfile.TarError) as error:
        print(f"evidence packaging/verification failed: {error}; inspect {output}", file=sys.stderr); return 1
    print(f"{session.manifest['status']}: {output}\nVerified archive: {archive}\nChecksum: {archive}.sha256")
    return 0 if session.manifest["status"] == "passed" else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", help="profile ID or JSON path")
    parser.add_argument("--output", type=Path, help="new evidence directory")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--mode", choices=["check", "all"], default="check")
    parser.add_argument("--compiler")
    parser.add_argument("--threads", type=int, nargs="+")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--quick", action="store_true", help="short smoke timings, not research evidence")
    parser.add_argument("--sanitizers", action="store_true", help="additional separate debug checks")
    parser.add_argument("--plan", action="store_true", help="inspect target configuration without executing or creating output")
    args = parser.parse_args()
    if args.list:
        for path in sorted((ROOT / "platforms").glob("*.json")):
            profile = load_profile(path); print(f"{profile['id']}: {profile['description']}")
        return 0
    if not args.profile or not args.output: parser.error("--profile and --output are required")
    if args.jobs is not None and not positive(args.jobs, 128): parser.error("invalid --jobs")
    path = Path(args.profile)
    if not path.is_file(): path = ROOT / "platforms" / (args.profile + ".json")
    try:
        profile = load_profile(path)
        if args.compiler and args.compiler not in profile["compilers"]: raise ValueError("compiler must be listed in profile")
        if args.threads and (args.threads[0] != 1 or len(set(args.threads)) != len(args.threads) or not all(positive(n) for n in args.threads)):
            raise ValueError("invalid thread grid")
        if args.plan:
            print(json.dumps(dict(profile=profile, mode=args.mode, quick=args.quick,
                configure=configure_command(profile, args.compiler or profile["compilers"][0], args.output.resolve() / "build/release"),
                note="Plan only; native platform, compiler, affinity, correctness and runtime RVV remain unverified."), indent=2))
            return 0
        return execute(args, profile)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__": sys.exit(main())
