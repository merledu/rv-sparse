# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PLOTS = Path(__file__).resolve().parents[1] / "bench" / "plots"


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "requires matplotlib")
class BenchmarkPlotTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.out = Path(directory.name)

    def plot(self, script, rows):
        summary = self.out / "summary.csv"
        summary.write_text("matrix,kernel,op_mean,speedup_vs_baseline,status\n" + rows)
        result = subprocess.run(
            [sys.executable, str(PLOTS / script), str(summary)],
            env=dict(os.environ, MPLBACKEND="Agg"),
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_contiguous_only_sweep(self):
        rows = "wiki-Vote,scalar_f32,547.5,1.0,ok\nwiki-Vote,contig_f32,547.5,0.56,ok\n"
        output = self.plot("speedup_overview.py", rows)
        self.assertIn("contiguous-run: mean=0.560", output)
        self.assertNotIn("adaptive:", output)
        for ext in ("pdf", "png"):
            self.assertTrue((self.out / ("speedup_overview." + ext)).is_file())
        self.plot("speedup_oprow.py", rows)
        self.assertFalse((self.out / "speedup_vs_oprow.png").exists())

    def test_no_usable_speedups(self):
        rows = "a,rvv_f32,12,3.0,FAIL\nb,contig_f32,22,,ok\n"
        for name in ("speedup_overview.py", "speedup_oprow.py"):
            self.plot(name, rows)
        self.assertFalse(list(self.out.glob("*.png")))
