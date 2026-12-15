"""OPEN-02B: the NPU head-parity harness cannot pass vacuously.

These pin the fail-closed contract of tools/xdna1/npu_head_parity.py,
hardware-free:

- zero compared heads is a FAIL, never a PASS
- an expected head missing from the NPU or from ORT fails
- a non-finite reference, or a non-finite NPU head, fails
- a head outside the bound fails
- hostpass resolution refuses anything but the packaged library

The accepted path is exercised on the device by the qualification
procedure itself; here only the refusal logic is pinned.
"""
import importlib.util
import os
import unittest

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
TOOL = os.path.join(REPO, "tools", "xdna1", "npu_head_parity.py")


def load():
    try:
        import onnxruntime  # noqa: F401
    except ImportError:  # pragma: no cover
        raise unittest.SkipTest("onnxruntime not installed")
    spec = importlib.util.spec_from_file_location("npu_head_parity", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CompareHeadsTest(unittest.TestCase):
    def setUp(self):
        self.m = load()
        self.good = {"a": np.ones((1, 4, 5, 5), np.float32)}


class ZeroHeadsTest(unittest.TestCase):
    def test_no_expected_heads_is_a_fail_not_a_vacuous_pass(self):
        m = load()
        ok, worst, lines = m.compare_heads([], {}, {}, 5e-2)
        self.assertFalse(ok)
        self.assertEqual(worst, 0.0)
        self.assertTrue(lines and "nothing to compare" in lines[0])


class MissingAndNonFiniteTest(CompareHeadsTest):
    def test_head_missing_from_npu_fails(self):
        ok, _, lines = self.m.compare_heads(["a"], {}, self.good, 5e-2)
        self.assertFalse(ok)
        self.assertIn("MISSING", lines[0])

    def test_head_missing_from_ort_fails(self):
        ok, _, lines = self.m.compare_heads(["a"], self.good, {}, 5e-2)
        self.assertFalse(ok)
        self.assertIn("MISSING", lines[0])

    def test_nonfinite_ort_reference_fails(self):
        ref = {"a": np.full((1, 4, 5, 5), np.nan, np.float32)}
        ok, _, lines = self.m.compare_heads(["a"], self.good, ref, 5e-2)
        self.assertFalse(ok)
        self.assertIn("ORT reference", lines[0])

    def test_nonfinite_npu_head_fails(self):
        got = {"a": np.full((1, 4, 5, 5), np.inf, np.float32)}
        ok, _, lines = self.m.compare_heads(["a"], got, self.good, 5e-2)
        self.assertFalse(ok)
        self.assertIn("NONFINITE on the NPU", lines[0])

    def test_one_bad_head_among_good_ones_fails_the_run(self):
        ref = dict(self.good, b=np.ones((1, 4, 5, 5), np.float32))
        got = dict(self.good, b=np.zeros((1, 4, 5, 5), np.float32))
        ok, _, lines = self.m.compare_heads(["a", "b"], got, ref, 5e-2)
        self.assertFalse(ok)
        self.assertEqual(sum("OVER" in ln for ln in lines), 1)


class BoundTest(CompareHeadsTest):
    def test_within_bound_passes_and_reports_deviation(self):
        got = {"a": np.full((1, 4, 5, 5), 1.02, np.float32)}
        ok, worst, _ = self.m.compare_heads(["a"], got, self.good, 5e-2)
        self.assertTrue(ok)
        self.assertAlmostEqual(worst, 0.02, places=6)

    def test_outside_bound_fails(self):
        got = {"a": np.full((1, 4, 5, 5), 1.2, np.float32)}
        ok, _, lines = self.m.compare_heads(["a"], got, self.good, 5e-2)
        self.assertFalse(ok)
        self.assertIn("OVER", lines[0])

    def test_zero_reference_uses_absolute_difference(self):
        # max|want| == 0: a relative bound is undefined, so the
        # deviation is taken as the absolute one. This is a deliberate
        # choice: an all-zero reference with a near-zero NPU head is
        # agreement; a zero reference with a clearly non-zero NPU head
        # still fails because the bound applies to the absolute value.
        ref = {"a": np.zeros((1, 4, 5, 5), np.float32)}
        got = {"a": np.full((1, 4, 5, 5), 0.01, np.float32)}
        ok, worst, _ = self.m.compare_heads(["a"], got, ref, 5e-2)
        self.assertTrue(ok)
        self.assertAlmostEqual(worst, 0.01, places=6)
        got = {"a": np.full((1, 4, 5, 5), 0.5, np.float32)}
        ok, worst, _ = self.m.compare_heads(["a"], got, ref, 5e-2)
        self.assertFalse(ok)

    def test_shape_mismatch_fails(self):
        got = {"a": np.ones((1, 4, 6, 6), np.float32)}
        ok, _, lines = self.m.compare_heads(["a"], got, self.good, 5e-2)
        self.assertFalse(ok)
        self.assertIn("SHAPE", lines[0])


class PackagedHostpassTest(unittest.TestCase):
    def test_refuses_a_library_that_is_not_the_packaged_one(self):
        # In a checkout there is no libhostpass.so next to the module, so
        # resolution would fall back to a build from source: parity must
        # refuse rather than exercise unreviewed bytes. (Inside the
        # appliance image the packaged library resolves and this passes;
        # that positive case is verified against the real image.)
        m = load()
        so = m.hostpass._resolve_so()
        packaged = os.path.join(m.hostpass._here, "libhostpass.so")
        if os.path.abspath(so) == os.path.abspath(packaged):
            self.skipTest("checkout has a packaged libhostpass.so")
        with self.assertRaises(RuntimeError):
            m.packaged_hostpass()


if __name__ == "__main__":
    unittest.main()
