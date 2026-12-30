# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_kernels import differences, snapshot


class KernelPreservation(unittest.TestCase):
    def setUp(self):
        self.old = {"kernels": {"0": {"name": "scalar", "executor": "old_symbol"}},
                    "sources": {"old.c": "original"}}

    def test_append_only(self):
        new = copy.deepcopy(self.old)
        new["kernels"]["1"] = {"name": "new", "executor": "new_symbol"}
        new["sources"]["new.c"] = "new"
        self.assertTrue(differences(self.old, new))
        self.assertFalse(differences(self.old, new, allow_new=True))

    def test_no_repointing_or_deletion_even_with_fix_flag(self):
        new = copy.deepcopy(self.old); new["kernels"]["0"]["executor"] = "replacement"
        self.assertTrue(differences(self.old, new, True, True))
        new = copy.deepcopy(self.old); del new["sources"]["old.c"]
        self.assertTrue(differences(self.old, new, True, True))

    def test_source_changes_need_explicit_correctness_record(self):
        new = copy.deepcopy(self.old); new["sources"]["old.c"] = "fixed"
        self.assertTrue(differences(self.old, new, True))
        self.assertFalse(differences(self.old, new, True, True))

    def test_all_current_kernels_have_stable_entries(self):
        current = snapshot()
        self.assertGreaterEqual(len(current["kernels"]), 12)
        self.assertIn("src/kernels/spgemm/accum_scalar_f32.c", current["sources"])

    def test_spmm_identity_is_append_only(self):
        old = copy.deepcopy(self.old)
        new = copy.deepcopy(old); new["spmm_kernels"] = {"1": {"name": "pair", "executor": "pair_fn"}}
        self.assertTrue(differences(old, new))
        self.assertFalse(differences(old, new, allow_new=True))
        old = copy.deepcopy(new); new["spmm_kernels"]["1"]["executor"] = "replacement"
        self.assertTrue(differences(old, new, True, True))


if __name__ == "__main__": unittest.main()
