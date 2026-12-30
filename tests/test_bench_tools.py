# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from summarize_suite import summarize
from tune import recommendations
from run_formats import summarize_formats
from run_suite import command_output, git_metadata


def sample(algorithm, time, block=0, **updates):
    row = dict(binary_label="current", case="tiny", algorithm=algorithm, mode="numeric", threads="1",
               matrix_seed="42", batch="2", rows="1", k="1", cols="1", nnz_a="1", nnz_b="1",
               nnz_c="1", products="1", input_signature="abc", time_s=str(time), correct="1", block=str(block),
               workspace_bytes="4", retained_payload_bytes="16", analysis_s="0.1", selected=algorithm, dtype="f32")
    row.update(updates)
    return row


class BenchmarkAnalysis(unittest.TestCase):
    def test_exported_revision_wins_over_an_unrelated_parent_checkout(self):
        with patch("run_suite.command_output", side_effect=["parent-revision", "", "", None, None]), \
                patch("run_suite.Path.read_text", return_value="a" * 40):
            result = git_metadata()
        self.assertEqual(result["git_revision"], "a" * 40)
        self.assertEqual(result["source_revision_origin"], "archive_export")
        self.assertEqual(result["git_context_revision"], "parent-revision")

    def test_missing_optional_metadata_command(self):
        with patch("run_suite.subprocess.run", side_effect=FileNotFoundError()):
            self.assertIsNone(command_output(["git", "--version"]))

    def test_git_status_leading_state_space_is_preserved(self):
        result = SimpleNamespace(returncode=0, stdout=" M source.c\n")
        with patch("run_suite.subprocess.run", return_value=result):
            self.assertEqual(command_output(["git", "status", "--porcelain"]), " M source.c")

    def test_git_provenance_retains_both_checkout_views(self):
        # A normalized checkout must not erase the original dirty report or
        # silently alter repository/user configuration to manufacture a clean tree.
        outputs = ["revision", " M README.md", "", "false", "true"]
        with patch("run_suite.command_output", side_effect=outputs) as command:
            result = git_metadata()
        self.assertEqual(result["git_status"], " M README.md")
        self.assertEqual(result["git_status_line_endings_normalized"], "")
        self.assertEqual(result["git_checkout_policy"]["core.autocrlf"], "false")
        self.assertTrue(all("--global" not in call.args[0] and "--local" not in call.args[0]
                            for call in command.call_args_list))
        self.assertTrue(all(call.args[0][1] != "config" or "--get" in call.args[0]
                            for call in command.call_args_list))

    def test_normalized_provenance_still_records_source_edits(self):
        with patch("run_suite.command_output", side_effect=["revision", " M source.c", " M source.c", None, None]):
            result = git_metadata()
        self.assertEqual(result["git_status_line_endings_normalized"], " M source.c")
        self.assertIsNone(result["git_checkout_policy"]["core.filemode"])

    def test_known_speedup(self):
        rows = [sample(a, t, b) for b in range(3) for a, t in [("scalar", 2), ("hash", 1)]]
        result = {r["algorithm"]: r for r in summarize(rows, replicates=100)}
        self.assertEqual(result["hash"]["speedup"], 2)
        self.assertEqual(result["hash"]["speedup_ci95_low"], 2)
        self.assertEqual(result["scalar"]["speedup_ci95_high"], 1)

    def test_invalid_samples_and_mismatched_work(self):
        for row in [sample("scalar", 0), sample("scalar", float("nan")), sample("scalar", 1, correct="0")]:
            with self.assertRaises(ValueError): summarize([row], replicates=100)
        with self.assertRaises(ValueError):
            summarize([sample("scalar", 2), sample("hash", 1, products="2")], replicates=100)
        with self.assertRaises(ValueError):
            summarize([sample("scalar", 2), sample("hash", 1, input_signature="different")], replicates=100)

    def test_never_mix_threads(self):
        rows = [sample("scalar", 2), sample("hash", 1, threads="4")]
        result = {r["algorithm"]: r for r in summarize(rows, replicates=100)}
        self.assertEqual(result["hash"]["speedup"], "")

    def test_tuning_is_a_candidate_profile(self):
        rows = summarize([sample("scalar", 2), sample("hash", 1)], replicates=100)
        profile = recommendations(rows)
        self.assertEqual(profile[0]["algorithm"], "hash")
        self.assertIn("held-out", profile[0]["status"])

    def test_format_amortization_and_non_amortizing_cases(self):
        def row(fmt, conversion, mv):
            return dict(dataset="blocks", format=fmt, rows="4", cols="4", nnz="8", slots="8",
                        payload_bytes="64", block="0", conversion_s=str(conversion), spmv_s=str(mv), correct="1")
        rows = [row("csr", 0, 2), row("bsr4x4", 5, 1), row("ell", 7, 3)]
        output = {r["format"]: r for r in summarize_formats(rows, 100)}
        self.assertEqual(output["bsr4x4"]["break_even_multiplies"], 5)
        self.assertEqual(output["bsr4x4"]["spmv_speedup"], 2)
        self.assertEqual(output["ell"]["break_even_multiplies"], "")


if __name__ == "__main__": unittest.main()
