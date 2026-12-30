# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import platform_info as info


class Inventory(unittest.TestCase):
    def test_source_fingerprint_uses_case_sensitive_portable_path_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); (root / "src").mkdir()
            files = [("CMakeLists.txt", b"C\r\n"), ("Makefile", b"M\n"),
                     ("src/Z.c", b"Z\n"), ("src/a.c", b"a\n")]
            expected = hashlib.sha256()
            for name, contents in files:
                (root / name).write_bytes(contents)
                expected.update(name.encode() + b"\0" + contents.replace(b"\r\n", b"\n") + b"\0")
            with patch.object(info, "REPO", root):
                report = info.collect(root=root, runner=lambda argv: dict(returncode=None, error="missing"))
            self.assertEqual(report["source_tree_sha256"], expected.hexdigest())
    def test_heterogeneous_vendor_extensions_are_not_common(self):
        result = info.isa_summary("isa : rv64imafdcv_zba_ime\nisa : rv64imafdcv_zba\n")
        self.assertTrue(result["v_advertised_on_all_reported_harts"])
        self.assertNotIn("ime", result["common_named_extensions"])
        self.assertIn("ime", result["varying_named_extensions"])
        self.assertIsNone(result["vlen_bits"])
        self.assertFalse(info.isa_summary("isa : rv64imafdc\nisa : rv64imafdcv\n")["v_advertised_on_all_reported_harts"])

    def test_missing_commands_and_proc_still_produce_shareable_inventory(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(info.os.environ, {"PRIVATE_TOKEN": "do-not-collect"}, clear=True):
            root = Path(folder)
            (root / "SOURCE_REVISION").write_text("a" * 40)
            def absent(argv): return dict(argv=argv, returncode=None, error="FileNotFoundError")
            with patch.object(info, "REPO", root): report = info.collect(root=root, runner=absent)
            self.assertEqual(report["source_revision"], "a" * 40)
            self.assertEqual(report["source_revision_origin"], "archive_export")
            with patch.object(info, "REPO", root):
                nested = info.collect(root=root, runner=lambda argv: dict(returncode=0, stdout="b" * 40))
            self.assertEqual(nested["source_revision"], "a" * 40)
            self.assertEqual(nested["git_context_revision"], "b" * 40)
            self.assertEqual(len(report["source_tree_sha256"]), 64)
            self.assertNotIn("PRIVATE_TOKEN", report["environment"])
            self.assertNotIn("node", report)
            output = root / "new-output"
            info.save(output, report)
            saved = json.loads((output / "platform.json").read_text())
            self.assertEqual(saved["schema"], 1)
            self.assertIn("error", saved["cpuinfo"])
            with self.assertRaises(FileExistsError): info.save(output, report)

    def test_bounded_reads_and_command_timeouts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample"; path.write_bytes(b"0123456789")
            self.assertEqual(info.read_text(path, 4), dict(text="0123", truncated=True))
        with patch.object(info.subprocess, "run", side_effect=subprocess.TimeoutExpired(["tool"], 10)):
            self.assertEqual(info.run_command(["tool"])["error"], "TimeoutExpired")
        with patch.object(info.subprocess, "run", side_effect=FileNotFoundError()):
            self.assertIsNone(info.run_command(["missing"])["returncode"])


if __name__ == "__main__": unittest.main()
