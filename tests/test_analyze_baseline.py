# Copyright (C) 2026 rv-sparse contributors
# SPDX-License-Identifier: GPL-3.0-only

import unittest

from bench.analyze import add_speedups


class BaselineTest(unittest.TestCase):
    def setUp(self):
        self.summary = {}
        self.scalar = self.add("baseline", "scalar_f32", 4, "-fno-tree-vectorize")
        self.autovec = self.add("autovec", "scalar_f32", 2)
        self.rvv = self.add("intrinsic", "rvv_f32", 1)

    def add(self, arm, kernel, time, flags="-", label="A"):
        key = (label, "gcv", flags, kernel, "f32")
        entry = dict(arm=arm, time_median=time, _times=[time] * 4, status="ok")
        self.summary[key] = entry
        return entry

    def test_scalar_kernel_shared_by_two_arms(self):
        other = self.add("autovec", "scalar_f32", 3, label="B")
        add_speedups(self.summary, "gcv", baseline_kernel="scalar_f32")

        for entry, expected in (
            (self.scalar, 1), (self.autovec, 2), (self.rvv, 4), (other, 1)
        ):
            for field in ("speedup", "speedup_same_build", "speedup_lo", "speedup_hi"):
                self.assertEqual(entry[field], expected, field)

    def test_alternate_kernel_still_prefers_default_flags(self):
        tuned = self.add("intrinsic", "rvv_f32", 0.5, "-DTHRESHOLD=8")
        add_speedups(self.summary, "gcv", baseline_kernel="rvv_f32")
        self.assertEqual(self.rvv["speedup"], 1)
        self.assertEqual(tuned["speedup"], 2)

    def test_equal_medians_do_not_imply_an_exact_ratio(self):
        self.autovec.update(time_median=4, _times=[2, 3, 5, 6])
        add_speedups(self.summary, "gcv", baseline_kernel="scalar_f32")
        self.assertEqual(self.autovec["speedup"], 1)
        self.assertLess(self.autovec["speedup_lo"], 1)
        self.assertGreater(self.autovec["speedup_hi"], 1)
