#!/usr/bin/env python3
# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
"""Regenerate the locality experiment's report from retained raw/summary data."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |",
        "| " + " | ".join("---" for _ in head) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def us(value): return f"{float(value) * 1e6:.3f}"


def main():
    raw, summary = read("raw.csv"), read("summary.csv")
    metadata = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
    if len(raw) != 1890 or any(r["correct"] != "1" or r["actual_threads_last"] != "1" for r in raw):
        raise ValueError("missing/invalid samples or unexpected observed teams")
    for r in raw:
        if r["mode"] == "end-to-end" and (r["actual_threads_min"], r["actual_threads_max"]) != ("1", "1"):
            raise ValueError("unexpected end-to-end team variation")
    index = {(r["case"], r["algorithm"], r["mode"]): r for r in summary}
    cases = sorted({r["case"] for r in summary})
    sections = [f"""# Locality experiment: x86 host evidence — 2026-11-29

Measured revision: `{metadata['git_revision']}`; last library-source commit
`186444a`. CPU: {metadata['cpu']}. Environment: {metadata['platform']}.
Compiler: {metadata['compiler'].splitlines()[0]}. Flags: `{metadata['flags']}`.
This is a same-binary scalar comparison on WSL2 x86-64, not a native RVV result.

The runner retained **{len(raw)} validated samples**: six deterministic FP32
cases, five available algorithms, three timing modes and 21 samples/group from
three randomized process blocks, seven measured batches/block, ten operations
per batch and three warmup batches. Seed is 42. Both vector-window variants
were unavailable: {len(metadata['skipped'])} process configurations record SKIP,
without timings. No other build/test/benchmark jobs ran during these measurements.
Warm allocation/cache state, uncontrolled frequency, no affinity pinning and
virtualization limit interpretation. No samples were dropped.

The summary uses 2,000 hierarchical bootstrap replicates (seed 2026): process
blocks then within-block samples. Tables show median microseconds and 95%
intervals. Speedup is same-case/mode scalar SPA median divided by window median.
The intervals cannot correct correlated VM noise or dataset bias. Raw input
signatures, correctness, compiler/binary SHA256, commands and both ordinary and
explicitly CRLF-normalized Git status are preserved in metadata. The normalized
view is clean; ordinary WSL Git reports Windows checkout line endings.

All requested/planned/last observed teams were one; end-to-end min/max also
observed one throughout each batch. Numeric/values modes observe only their last
operation. This run makes no parallel scaling claim. Structural FLOPs use
exactly 2P, including explicit numerical zeros. Logical workspace/plan payload
exclude allocator overhead, symbolic/transient peaks and process RSS.

## Workloads and scratch

`wide` has scattered B columns and many occupied windows. `overlap` uses 32 A
contributions to a common 64-column B support at columns 4093..4156, deliberately
crossing a window boundary. They are synthetic controls, not application data.
Other workload generators/signatures are unchanged from the previous suite.
"""]
    sections.append(table(["Case", "M x K x N", "P / output nnz", "SPA/window scratch bytes", "Window retained bytes"], [
        [case, " x ".join(index[case, "scalar", "numeric"][k] for k in ("rows", "k", "cols")),
         index[case, "scalar", "numeric"]["products"] + " / " + index[case, "scalar", "numeric"]["nnz_c"],
         index[case, "scalar", "numeric"]["workspace_bytes"] + "/" + index[case, "window", "numeric"]["workspace_bytes"],
         index[case, "window", "numeric"]["retained_payload_bytes"]] for case in cases]))
    for mode in ("numeric", "values", "end-to-end"):
        sections.append(f"\n## {mode}\n")
        rows = []
        for case in cases:
            base, row = index[case, "scalar", mode], index[case, "window", mode]
            rows.append([case, us(base["median_s"]),
                f"{us(row['median_s'])} [{us(row['latency_ci95_low'])}, {us(row['latency_ci95_high'])}]",
                f"{float(row['speedup']):.2f} [{float(row['speedup_ci95_low']):.2f}, {float(row['speedup_ci95_high']):.2f}]"])
        sections.append(table(["Case", "SPA median us", "Window us [CI]", "SPA/window ratio [CI]"], rows))
    sections.append("""
Numeric includes checked dispatch, scratch initialization, index copies and
execution; values omits index copies after binding. End-to-end includes creating
the plan, analysis, allocation, execution and release, excluding result checking.
Compare within one mode. Complete scalar/hash/mixed-hash/heap/window results,
latency intervals, symbolic time and GFLOP/s remain in [summary.csv](summary.csv).

## Findings and regressions

Window numeric improves the collision diagnostic relative to SPA (1.67x median,
95% interval [1.52,2.20]), while reducing scratch from 262,144 to 16,448 bytes.
Its bounded working range is a plausible benefit on this structured stride;
hardware cache/conflict counters were not measured, so the cause is not proved.
Collision end-to-end regresses because the full inspector/executor costs differ.

Wide, overlap, blocks, banded and hypersparse numeric medians regress against
SPA in this run. Fragmented windows add cursor/span scheduling; clustered output
already has intrinsic locality in SPA. The global dimension alone therefore
does not justify window selection. Sparse symbolic multiway merging is also
expensive for many repeated contributions: overlap end-to-end is particularly
poor. Hypersparse end-to-end improves despite slower numeric execution because
the sparse symbolic path avoids dimension-sized dense setup. These are separate
phase tradeoffs, not one universal speedup.

DEFAULT and AUTO policy remain unchanged. Keep this as an explicit experiment.
Cursor-window scratch bounds do not prove lower total process memory: retained
output indices can dominate. Full product materialization is avoided, but every
occupied window still checks each A-row contribution, O(P+Z+sum(F_i*T_i)).
Possible follow-ups include a cached fragment schedule and row-relative window
origins; they require new identities, memory accounting and native evaluation.

## Reproduce and remaining work

Follow [the benchmark methodology](../../../bench/PERFORMANCE.md); build the
same revision with the recorded compiler/flags and run the commands in
[metadata.json](metadata.json) into a fresh directory. Regenerate statistics:

```sh
python3 bench/summarize_suite.py docs/performance/host-2026-11-29/raw.csv \\
  --output docs/performance/host-2026-11-29/summary.csv
python3 docs/performance/host-2026-11-29/analyze_evidence.py
```

[raw.csv](raw.csv) retains all samples. Functional RVV/asm tests passed GCC and
Clang cross builds, VLEN 128/256/512 and no-vector fallback; see the
[research validation record](../../research_pass_2026-11-29.md). Generated asm
and intrinsic object disassembly is retained with that record. No native
intrinsics-versus-asm or paired-row SpMM timing is available. QEMU times are not
reported as performance. Representative real matrices, same-hardware competitors,
hardware counters and independent reproduction remain required before a research
novelty or competitiveness claim.
""")
    (HERE / "report.md").write_text("\n\n".join(sections).rstrip() + "\n", encoding="utf-8")
    print(HERE / "report.md")


if __name__ == "__main__": main()
