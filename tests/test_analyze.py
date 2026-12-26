# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only

import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class AnalyzeTest(unittest.TestCase):
    def test_failed_runs_do_not_produce_speedups(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw.csv"
            with raw.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "label", "build", "kernel", "dtype", "arm", "cflags",
                    "time_s", "gops", "correct", "nnz_c", "flops",
                ])

                def runs(label, kernel, arm, time, fail=False, flags="-"):
                    for i in range(4):
                        writer.writerow([
                            label, "gcv", kernel, "f32", arm, flags, time,
                            4 / time, int(not fail or i != 0), 2, 4,
                        ])

                runs("a", "scalar_f32", "baseline", 4)
                runs("a", "rvv_f32", "rvv", 1, fail=True)
                runs("a", "contig_f32", "rvv", 2)
                runs("b", "scalar_f32", "baseline", 4, fail=True)
                runs("b", "scalar_f32", "baseline", 3, flags="-O2")
                runs("b", "rvv_f32", "rvv", 1)

            subprocess.run(
                [sys.executable, "bench/analyze.py", raw],
                check=True, stdout=subprocess.DEVNULL,
            )
            with (raw.parent / "summary.csv").open(newline="") as f:
                rows = {(r["matrix"], r["kernel"], r["cflags"]): r
                        for r in csv.DictReader(f)}

        failed = rows["a", "rvv_f32", "-"]
        self.assertEqual(failed["status"], "FAIL")
        self.assertEqual(float(failed["time_median_s"]), 1)
        for row in (failed, rows["b", "scalar_f32", "-"], rows["b", "rvv_f32", "-"]):
            for field, value in row.items():
                if field.startswith("speedup_"):
                    self.assertEqual(value, "", (row["matrix"], row["kernel"], field))

        control = rows["a", "contig_f32", "-"]
        self.assertEqual(float(control["speedup_vs_baseline"]), 2)
        self.assertEqual(float(control["speedup_vs_scalar_same_build"]), 2)
        self.assertEqual(control["speedup_significant"], "yes")
