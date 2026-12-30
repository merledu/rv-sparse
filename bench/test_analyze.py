# SPDX-License-Identifier: GPL-3.0-only
import math
import unittest

from bench.analyze import add_speedups


class SpeedupTests(unittest.TestCase):
    def test_equal_medians_do_not_make_a_tuned_kernel_its_own_reference(self):
        default = ("wiki-Vote", "gcv", "-", "rvv_f32", "f32")
        tuned = ("wiki-Vote", "gcv", "-DTILE=8", "rvv_f32", "f32")
        for samples in ([1, 2, 2, 3], [2, 2]):
            with self.subTest(samples=samples):
                summary = {
                    default: {"time_median": 2, "_times": [2] * 4},
                    tuned: {"time_median": 2, "_times": samples},
                }
                add_speedups(summary, "gcv", baseline_kernel="rvv_f32")
                self.assertEqual(summary[default]["speedup_lo"], 1)
                self.assertEqual(summary[default]["speedup_hi"], 1)
                result = summary[tuned]
                self.assertEqual(result["speedup"], 1)
                if len(samples) < 4:
                    self.assertTrue(math.isnan(result["speedup_lo"]))
                    self.assertTrue(math.isnan(result["speedup_hi"]))
                else:
                    self.assertLess(result["speedup_lo"], 1)
                    self.assertGreater(result["speedup_hi"], 1)
                    self.assertFalse(result["significant"])
