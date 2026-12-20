"""Hardware-free tests for XDNA1 artifact packing and runtime-plan validation."""

import copy
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from frigate_xdna.backends.xdna1 import make_artifact, plan_io, plan_model


def _w(rng, name, shape):
    return numpy_helper.from_array(
        (rng.standard_normal(shape) * 0.1).astype(np.float32), name
    )


def _tiny_model(two_segments=True):
    rng = np.random.default_rng(1)
    inits = [
        _w(rng, "w0", (32, 3, 3, 3)),
        numpy_helper.from_array(np.zeros(32, np.float32), "b0"),
        _w(rng, "w1", (32, 32, 1, 1)),
        numpy_helper.from_array(np.zeros(32, np.float32), "b1"),
    ]
    nodes = [
        helper.make_node(
            "Conv", ["images", "w0", "b0"], ["c0"], name="/m/c0",
            strides=[2, 2], pads=[1, 1, 1, 1], kernel_shape=[3, 3],
        ),
        helper.make_node(
            "Conv", ["c0", "w1", "b1"], ["c1"], name="/m/c1",
            strides=[1, 1], pads=[0, 0, 0, 0], kernel_shape=[1, 1],
        ),
    ]
    out = "c1"
    if two_segments:
        inits += [
            _w(rng, "w2", (32, 32, 1, 1)),
            numpy_helper.from_array(np.zeros(32, np.float32), "b2"),
        ]
        nodes += [
            helper.make_node(
                "MaxPool", ["c1"], ["p1"], name="/m/p1",
                kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2],
            ),
            helper.make_node(
                "Conv", ["p1", "w2", "b2"], ["c2"], name="/m/c2",
                strides=[1, 1], pads=[0, 0, 0, 0], kernel_shape=[1, 1],
            ),
        ]
        out = "c2"
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT,
                                       [1, 3, 64, 64])],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    )


class TestBuildArtifact(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = _tiny_model()
        self.model_path = os.path.join(self.tmp.name, "model.onnx")
        onnx.save(self.model, self.model_path)
        self.P = plan_model.build(self.model, 64)
        self.stream_dir = os.path.join(self.tmp.name, "streams")
        os.makedirs(self.stream_dir)
        for a, b in self.P.segments:
            with open(os.path.join(self.stream_dir, f"seg{a}_{b}.bin"),
                      "wb") as f:
                f.write(f"stream-{a}-{b}".encode())
        self.xclbin = os.path.join(self.tmp.name, "model.xclbin")
        with open(self.xclbin, "wb") as f:
            f.write(b"XCLBIN-BYTES")
        self.out = os.path.join(self.tmp.name, "model.rai")

    def test_build_artifact_packs_valid_archive(self):
        manifest = make_artifact.build_artifact(
            self.model_path, self.xclbin, self.stream_dir, self.out, "npu",
            m=64)
        with open(self.model_path, "rb") as f:
            want_sha = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(manifest["dev"], "npu")
        self.assertEqual(manifest["source_sha256"], want_sha)
        self.assertEqual(manifest["layers"], len(self.P.layers))
        self.assertEqual(manifest["plan"]["segments"],
                         [list(s) for s in self.P.segments])
        self.assertEqual(manifest["plan"]["heads"], list(self.P.head_tensors))
        self.assertEqual(manifest["plan"]["input_size"], 64)
        self.assertEqual(
            manifest["sizes"],
            {"weights_elems": int(self.P.w_elems),
             "arena_elems": int(self.P.act_elems)},
        )
        self.assertNotIn("dfl_head", manifest)
        got_manifest, mem = plan_io.read(self.out)
        self.assertEqual(got_manifest["format"], plan_io.FORMAT)
        self.assertEqual(got_manifest["source_sha256"], want_sha)
        self.assertEqual(
            set(mem),
            {"manifest.json", "model.xclbin", "weights.bf16", "head.onnx"}
            | {f"seg{a}_{b}.bin" for a, b in self.P.segments},
        )
        self.assertEqual(mem["model.xclbin"], b"XCLBIN-BYTES")
        self.assertEqual(mem["seg0_2.bin"], b"stream-0-2")
        head = onnx.load_from_string(mem["head.onnx"])
        self.assertEqual(head.graph.output[0].name, "c2")

    def test_build_artifact_missing_stream_fails(self):
        os.unlink(os.path.join(self.stream_dir, "seg2_3.bin"))
        with self.assertRaises(FileNotFoundError):
            make_artifact.build_artifact(
                self.model_path, self.xclbin, self.stream_dir, self.out,
                "npu", m=64)


class TestRuntimePlanAndArchiveValidation(unittest.TestCase):
    def setUp(self):
        self.P = plan_model.build(_tiny_model(), 64)
        self.valid = plan_io.runtime_plan(self.P, self.P.head_tensors)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_load_runtime_plan_roundtrip_and_errors(self):
        loaded = plan_io.load_runtime_plan(copy.deepcopy(self.valid))
        self.assertEqual(loaded.segments, self.P.segments)
        self.assertEqual(loaded.heads, list(self.P.head_tensors))
        self.assertEqual(loaded.steps[0][0], "host")
        self.assertIsInstance(loaded.steps[0][1], SimpleNamespace)
        self.assertEqual(loaded.steps[1], ("layer", 0))

        bad = copy.deepcopy(self.valid)
        bad["heads"] = list(bad["heads"]) + ["missing"]
        with self.assertRaisesRegex(ValueError, "head tensor"):
            plan_io.load_runtime_plan(bad)
        for mutate, msg in (
            (lambda d: d["regions"][next(iter(d["regions"]))].update(base=-1),
             "lies outside"),
            (lambda d: d["regions"][next(iter(d["regions"]))].update(pitch=0),
             "lies outside"),
            (lambda d: d["slots"][next(iter(d["slots"]))].update(region="nope"),
             "slot region missing"),
            (lambda d: d["slots"][next(iter(d["slots"]))].update(c0=10 ** 6),
             "exceeds its region pitch"),
            (lambda d: (d.update(act_elems=1 << 30),
                        [r.update(pix=0) for r in d["regions"].values()]),
             "implausible arena size"),
        ):
            bad = copy.deepcopy(self.valid)
            mutate(bad)
            with self.assertRaisesRegex(ValueError, msg):
                plan_io.load_runtime_plan(bad)

    def _tar(self, members):
        path = os.path.join(self.tmp.name, "a.rai")
        with tarfile.open(path, "w") as tf:
            for name, data in members:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
        return path

    def _good_members(self):
        return [
            ("manifest.json",
             json.dumps({"format": plan_io.FORMAT}).encode()),
            ("model.xclbin", b"x"),
            ("weights.bf16", b"w"),
            ("head.onnx", b"h"),
        ]

    def test_read_rejects_unexpected_missing_duplicate_and_bad_format(self):
        mf, mem = plan_io.read(self._tar(self._good_members()))
        self.assertEqual(mf["format"], plan_io.FORMAT)
        self.assertEqual(mem["model.xclbin"], b"x")
        extra = self._tar(self._good_members() + [("evil.bin", b"e")])
        with self.assertRaisesRegex(ValueError, "unexpected artifact member"):
            plan_io.read(extra)
        missing = self._tar(self._good_members()[:-1])
        with self.assertRaisesRegex(ValueError, "artifact lacks head.onnx"):
            plan_io.read(missing)
        dup = self._good_members() + [("model.xclbin", b"y")]
        dup_path = self._tar(dup)
        with self.assertRaisesRegex(ValueError, "unexpected artifact member"):
            plan_io.read(dup_path)
        bad_fmt = [
            ("manifest.json", json.dumps({"format": "old"}).encode()),
            ("model.xclbin", b"x"), ("weights.bf16", b"w"),
            ("head.onnx", b"h"),
        ]
        bad_path = self._tar(bad_fmt)
        with self.assertRaisesRegex(ValueError, "unsupported artifact format"):
            plan_io.read(bad_path)

    def test_pack_is_atomic_and_roundtrips(self):
        path = os.path.join(self.tmp.name, "out.rai")
        streams = {(0, 1): b"\x01\x02", (1, 2): b"\x03"}
        plan_io.pack(path, {"kind": "test"}, b"xb", streams,
                     np.zeros(4, "uint16"), b"head")
        self.assertFalse(os.path.exists(path + ".tmp"))
        mf, mem = plan_io.read(path)
        self.assertEqual((mf["kind"], mf["format"]), ("test", plan_io.FORMAT))
        self.assertEqual(mem["seg0_1.bin"], b"\x01\x02")
        self.assertEqual(mem["seg1_2.bin"], b"\x03")
        self.assertEqual(mem["weights.bf16"], bytes(8))


if __name__ == "__main__":
    unittest.main()
