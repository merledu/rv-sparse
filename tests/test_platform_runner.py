# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
import argparse
import copy
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_platform as kit


class PlatformRunner(unittest.TestCase):
    def setUp(self):
        self.profile = kit.load_profile(kit.ROOT / "platforms/generic-linux-scalar.json")

    def test_rvv_profile_has_common_isa_and_explicit_threads(self):
        profile = kit.load_profile(kit.ROOT / "platforms/spacemit-x60.json")
        cmd = kit.configure_command(profile, "gcc", Path("build/target"))
        self.assertIn("-DRVSP_SCALAR_ISA=rv64gc", cmd)
        self.assertIn("-DRVSP_VECTOR_ISA=rv64gcv", cmd)
        self.assertIn("-DRVSP_ASSUME_RVV=OFF", cmd)
        self.assertEqual(profile["threads"], [1, 2, 4, 8])
        self.assertFalse(any("ime" in item for item in cmd))
        self.assertIsNone(profile["reported_hardware"]["vlen_bits"])

    def test_profile_typos_and_unsafe_scalar_isa_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            for update in ({"schema": 99}, {"threadz": [1]}, {"threads": [1, 1]}, {"threads": [True]},
                           {"rvv": True, "machine": "riscv64", "scalar_isa": "rv64gcv"}):
                candidate = copy.deepcopy(self.profile); candidate.update(update)
                path.write_text(json.dumps(candidate))
                with self.assertRaises(ValueError): kit.load_profile(path)

    def test_plan_does_not_create_output_or_run_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "never-created"
            argv = ["run_platform.py", "--profile", "spacemit-x60", "--output", str(output), "--plan"]
            with patch.object(sys, "argv", argv), patch.object(kit.subprocess, "run") as execute, patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(kit.main(), 0)
            execute.assert_not_called()
            self.assertFalse(output.exists())

    def test_early_failure_bundle_includes_manifest_but_not_build_products(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"; output.mkdir()
            session = kit.Session(output, {}, self.profile)
            (output / "build/release").mkdir(parents=True)
            (output / "build/release/private-binary").write_bytes(b"not-evidence")
            (output / "result.txt").write_text("failure evidence")
            (output / "nested").mkdir()
            (output / "nested/manifest.json").write_text("nested evidence")
            session.manifest["status"] = "failed"
            archive = session.archive()
            with tarfile.open(archive) as bundle:
                names = bundle.getnames()
                self.assertIn("run/manifest.json", names)
                self.assertFalse(any("private-binary" in name for name in names))
                manifest = json.load(bundle.extractfile("run/manifest.json"))
                self.assertEqual(manifest["status"], "failed")
                self.assertIn("result.txt", manifest["files"])
                self.assertIn("nested/manifest.json", manifest["files"])
                self.assertTrue(all("\\" not in key for key in manifest["files"]))
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(archive.with_name(archive.name + ".sha256").read_text(), digest + "  run.tar.gz\n")

    def test_failed_correctness_blocks_all_timings(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            args = argparse.Namespace(output=output, compiler=None, threads=[1], jobs=1, mode="all", quick=True, sanitizers=False)
            profile = copy.deepcopy(self.profile); profile["system"] = kit.platform.system(); profile["machine"] = "any"
            calls = []
            def fake(argv, **kw):
                text = list(map(str, argv)); calls.append(text)
                if "--capabilities" in text:
                    kw["stdout"].write(json.dumps(dict(rvv_compiled=0, rvv_usable=0, openmp=1, max_threads=1)))
                return SimpleNamespace(returncode=1 if text[0] == "ctest" else 0)
            with patch.object(kit, "collect", return_value={}), patch.object(kit, "save"), patch.object(kit.subprocess, "run", side_effect=fake), patch("sys.stdout", new_callable=io.StringIO), patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(kit.execute(args, profile), 1)
            self.assertFalse(any(any("run_suite.py" in item for item in argv) for argv in calls))
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "failed")
            self.assertTrue(output.with_name("run.tar.gz").exists())

    def test_scaling_mismatch_never_reports_requested_team_efficiency(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for requested, observed, time in [(1, 1, 2), (4, 2, 1)]:
                row = dict(case="tiny", algorithm="scalar", threads=str(requested), actual_threads_last=str(observed),
                    planned_threads=str(requested), input_signature="abc", products="4", dtype="f32", matrix_seed="42",
                    batch="2", mode="numeric", block="0", time_s=str(time), correct="1", workspace_bytes=str(4096 * requested))
                path = Path(folder) / f"{requested}.csv"; kit.write_csv(path, [row]); paths.append(path)
            result = Path(folder) / "scaling.csv"; kit.scaling_report(paths, result)
            rows = kit.read_csv(result)
            bad = next(row for row in rows if row["requested_threads"] == "4")
            self.assertEqual(bad["efficiency"], "")
            self.assertEqual(bad["observed_last_teams"], "2")
            self.assertEqual(bad["workspace_bytes"], "16384")
            self.assertEqual(bad["workspace_growth"], "4.0")

    def test_scaling_rejects_unstable_or_invalid_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            row = dict(case="occupancy", algorithm="hash", threads="1", actual_threads_last="1",
                planned_threads="1", input_signature="abc", products="512", dtype="f32", matrix_seed="42",
                batch="2", mode="numeric", block="0", time_s="1", correct="1", workspace_bytes="8192")
            path = Path(folder) / "raw.csv"
            for size in ("0", "-1", "1024"):
                kit.write_csv(path, [row, dict(row, block="1", workspace_bytes=size)])
                with self.assertRaises(ValueError): kit.scaling_report([path], Path(folder) / "summary.csv")


if __name__ == "__main__": unittest.main()
