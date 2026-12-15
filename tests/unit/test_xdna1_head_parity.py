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


# --- OPEN-02C: preconditions verified before any hardware is touched ----

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from unittest import mock  # noqa: E402

import onnx  # noqa: E402
from onnx import TensorProto, helper  # noqa: E402


def _save_model(path, shape=(1, 3, 8, 8), name="images",
                elem_type=TensorProto.FLOAT, drop_dims=False):
    dims = [None if (drop_dims and i == 2) else d
            for i, d in enumerate(shape)]
    inp = helper.make_tensor_value_info(name, elem_type, dims)
    out = helper.make_tensor_value_info("out", elem_type, dims)
    g = helper.make_graph([helper.make_node("Identity", [name], ["out"])],
                          "m", [inp], [out])
    onnx.save(helper.make_model(g, opset_imports=[
        helper.make_opsetid("", 18)]), path)
    return path


def _head_model(head_inputs):
    if not head_inputs:
        const = helper.make_tensor("c", TensorProto.FLOAT, [1], [0.0])
        g = helper.make_graph(
            [helper.make_node("Constant", [], ["o"], value=const)], "head",
            [], [helper.make_tensor_value_info("o", TensorProto.FLOAT, [1])])
    else:
        g = helper.make_graph(
            [helper.make_node("Identity", [h], [h + "_o"])
             for h in head_inputs], "head",
            [helper.make_tensor_value_info(h, TensorProto.FLOAT,
                                           [1, 4, 2, 2])
             for h in head_inputs],
            [helper.make_tensor_value_info(h + "_o", TensorProto.FLOAT,
                                           [1, 4, 2, 2])
             for h in head_inputs])
    return helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])


def _artifact(tmpdir, *, target="npu2", source_sha256, input_size=8,
              head_inputs=("h0", "h1")):
    from frigate_xdna.backends.xdna1 import plan_io

    path = os.path.join(tmpdir, "model.rai")
    manifest = {
        "source_sha256": source_sha256, "target": target,
        "plan": {"input_size": input_size, "segments": [(0, 1)]},
        "layers": 1, "sizes": {"weights_elems": 0, "arena_elems": 0},
    }
    plan_io.pack(path, manifest, b"xclbin", {(0, 1): b"stream"},
                 np.zeros(0, dtype="<u2"), _head_model(head_inputs)
                 .SerializeToString())
    return path


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


class PreconditionsTest(unittest.TestCase):
    """resolve_inputs: every offline precondition, nothing hardware."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fx-parity-")
        self.m = load()

    def _resolve(self, model, artifact, opt_in="npu2"):
        env = {"FXDNA_XDNA1_TARGET": opt_in} if opt_in is not None else {}
        err = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=False), \
                contextlib.redirect_stderr(err):
            if opt_in is None:
                os.environ.pop("FXDNA_XDNA1_TARGET", None)
            got, code = self.m.resolve_inputs(
                [artifact, model, os.path.join(self.tmp, "out.npz")])
        return got, code, err.getvalue()

    def test_matching_source_preconditions_pass(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"))
        art = _artifact(self.tmp, source_sha256=_sha(model))
        got, code, err = self._resolve(model, art)
        self.assertEqual(code, 0, err)
        self.assertEqual(got["expected"], ["h0", "h1"])
        self.assertEqual((got["in_name"], got["size"]), ("images", 8))
        self.assertEqual(got["source_sha256"], _sha(model))

    def test_source_hash_mismatch_is_env_error(self):
        a = _save_model(os.path.join(self.tmp, "a.onnx"))
        b = _save_model(os.path.join(self.tmp, "b.onnx"), shape=(1, 3, 4, 4))
        art = _artifact(self.tmp, source_sha256=_sha(a))
        got, code, err = self._resolve(b, art)
        self.assertEqual(code, 2)
        self.assertIsNone(got)
        self.assertIn("does not equal the artifact manifest", err)

    def test_missing_manifest_source_hash_is_env_error(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"))
        art = _artifact(self.tmp, source_sha256="")
        got, code, err = self._resolve(model, art)
        self.assertEqual(code, 2)
        self.assertIn("no source_sha256", err)

    def test_source_size_must_match_artifact_plan(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"), shape=(1, 3, 8, 8))
        art = _artifact(self.tmp, source_sha256=_sha(model), input_size=16)
        got, code, err = self._resolve(model, art)
        self.assertEqual(code, 2)
        self.assertIn("artifact plan expects 16x16", err)

    def test_unknown_target_is_env_error_not_fail(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"))
        art = _artifact(self.tmp, target="npu9", source_sha256=_sha(model))
        got, code, err = self._resolve(model, art, opt_in="npu9")
        self.assertEqual(code, 2)
        self.assertIsNone(got)

    def test_opt_in_mismatch_is_env_error(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"))
        art = _artifact(self.tmp, source_sha256=_sha(model))
        got, code, err = self._resolve(model, art, opt_in=None)
        self.assertEqual(code, 2)
        self.assertIsNone(got)

    def test_head_declaring_no_inputs_is_fail(self):
        model = _save_model(os.path.join(self.tmp, "m.onnx"))
        art = _artifact(self.tmp, source_sha256=_sha(model),
                        head_inputs=())
        got, code, err = self._resolve(model, art)
        self.assertEqual(code, 1)
        self.assertIsNone(got)

    def test_main_usage_and_missing_inputs_exit_2(self):
        with mock.patch.object(sys, "argv", ["p"]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.m.main(), 2)
        with mock.patch.object(sys, "argv", ["p", "/nonexistent.rai",
                                             "/nonexistent.onnx",
                                             os.path.join(self.tmp, "x.npz")]
                               ), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.m.main(), 2)

    def test_main_hash_mismatch_exits_2_without_activating(self):
        a = _save_model(os.path.join(self.tmp, "a.onnx"))
        b = _save_model(os.path.join(self.tmp, "b.onnx"), shape=(1, 3, 4, 4))
        self.assertNotEqual(_sha(a), _sha(b))
        art = _artifact(self.tmp, source_sha256=_sha(a))
        # from_artifact must never be reached on a hash mismatch
        with mock.patch.object(self.m.npu_pipeline.NpuPipeline,
                               "from_artifact",
                               side_effect=AssertionError("device touched")), \
                mock.patch.dict(os.environ, {"FXDNA_XDNA1_TARGET": "npu2"}), \
                mock.patch.object(sys, "argv",
                                  ["p", art, b, os.path.join(self.tmp,
                                                             "x.npz")]), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.m.main(), 2)


class SourceInputShapeTest(unittest.TestCase):
    """source_input validates the selected input's shape."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="fx-shape-")
        self.m = load()

    def _input(self, path, artifact_size=8):
        model = self.m.source_model(path)
        return self.m.source_input(model, artifact_size)

    def test_valid_shape_returns_name_and_size(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"))
        self.assertEqual(self._input(p), ("images", 8))

    def test_non_square_input_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"), shape=(1, 3, 8, 16))
        with self.assertRaises(self.m.EnvError):
            self._input(p)

    def test_wrong_channels_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"), shape=(1, 4, 8, 8))
        with self.assertRaises(self.m.EnvError):
            self._input(p)

    def test_wrong_rank_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"), shape=(3, 8, 8))
        with self.assertRaises(self.m.EnvError):
            self._input(p)

    def test_non_float32_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"),
                        elem_type=TensorProto.FLOAT16)
        with self.assertRaises(self.m.EnvError):
            self._input(p)

    def test_symbolic_dimension_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"), drop_dims=True)
        with self.assertRaises(self.m.EnvError):
            self._input(p)

    def test_size_mismatch_with_artifact_refused(self):
        p = _save_model(os.path.join(self.tmp, "m.onnx"))
        with self.assertRaises(self.m.EnvError):
            self._input(p, artifact_size=16)
