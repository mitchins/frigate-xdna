"""Hardware-free behavioural tests for the XDNA1 compile driver.

The compiler subprocess and artifact packer are faked; planning, xclbin
consistency checks, stream packaging and target/artifact propagation run for real.
"""

import contextlib
import hashlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from onnx import TensorProto, helper, numpy_helper, shape_inference

from frigate_xdna.backends.xdna1 import compile_model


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


class TestIdentityAndBuildStream(unittest.TestCase):
    def test_identity_hashes_sources_and_toolchain(self):
        versions = {"mlir-aie": "1.4.6", "llvm-aie": "22.0"}

        def fake_version(name):
            return versions[name]

        with mock.patch("importlib.metadata.version", side_effect=fake_version):
            a = compile_model.identity()
            b = compile_model.identity()
        self.assertEqual(a, b)
        self.assertEqual(set(a), {"recipe_config_sha256", "payload_sha256",
                                  "toolchain"})
        self.assertEqual(
            a["payload_sha256"],
            hashlib.sha256(a["toolchain"].encode()).hexdigest(),
        )
        self.assertIn("mlir-aie=1.4.6", a["toolchain"])
        self.assertIn("llvm-aie=22.0", a["toolchain"])
        with mock.patch("importlib.metadata.version",
                        side_effect=lambda n: "9.9" if n == "llvm-aie"
                        else versions[n]):
            c = compile_model.identity()
        self.assertEqual(a["recipe_config_sha256"], c["recipe_config_sha256"])
        self.assertNotEqual(a["payload_sha256"], c["payload_sha256"])

    def _args(self):
        return {
            "layers": "p:64:32:32:1:1:0:32:0:0:32:0:0:32:shr",
            "segments": "0:2,2:3",
            "a_elems": 4096,
            "w_elems": 8192,
            "act_elems": 136512,
            "sink": 182016,
        }

    def test_build_stream_command_log_and_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            seen = {}

            def fake_run(cmd, **kw):
                seen["cmd"] = cmd
                seen["kw"] = kw
                for arg in cmd:
                    if arg.startswith("--xclbin-path="):
                        with open(arg.split("=", 1)[1], "wb") as f:
                            f.write(b"xclbin")
                    if arg.startswith("--insts-path="):
                        with open(arg.split("=", 1)[1], "wb") as f:
                            f.write(b"insts")
                return SimpleNamespace(returncode=0, stdout="out", stderr="")

            with mock.patch.object(compile_model.subprocess, "run",
                                   side_effect=fake_run):
                seg, xb, ib = compile_model.build_stream(
                    self._args(), (0, 2), work, m=64, dev="npu")
            self.assertEqual(seg, (0, 2))
            self.assertTrue(xb.endswith("seg0_2/design.xclbin"))
            self.assertTrue(ib.endswith("seg0_2/insts.bin"))
            self.assertTrue(os.path.isfile(xb) and os.path.isfile(ib))
            with open(os.path.join(work, "seg0_2", "build.log")) as f:
                self.assertEqual(f.read(), "out")
            cmd = seen["cmd"]
            for flag, val in (("--dev", "npu"), ("--n-aie-cols", "4"),
                              ("--segment", "0:2"), ("--segments", "0:2,2:3"),
                              ("-m", "64")):
                self.assertEqual(
                    cmd[len(cmd) - 1 - cmd[::-1].index(flag) + 1], val)
            self.assertEqual(seen["kw"]["cwd"],
                             os.path.join(work, "seg0_2"))
            self.assertEqual(seen["kw"]["env"]["PYTHONHASHSEED"], "0")

    def test_build_stream_npu2_and_failures(self):
        with tempfile.TemporaryDirectory() as work:
            args = self._args()
            with mock.patch.object(
                    compile_model.subprocess, "run",
                    return_value=SimpleNamespace(returncode=1, stdout="",
                                                 stderr="UNSUPPORTED_MODEL: no\n")
            ):
                with self.assertRaises(SystemExit) as cm:
                    compile_model.build_stream(args, (0, 2), work, dev="npu2")
            self.assertIn("UNSUPPORTED_MODEL", str(cm.exception))
            with mock.patch.object(
                    compile_model.subprocess, "run",
                    return_value=SimpleNamespace(returncode=2, stdout="",
                                                 stderr="compiler tail\nerr\n")
            ):
                with self.assertRaisesRegex(RuntimeError,
                                            "stream build 0:2 failed \\(rc 2\\)"):
                    compile_model.build_stream(args, (0, 2), work, dev="npu")
            with mock.patch.object(
                    compile_model.subprocess, "run",
                    return_value=SimpleNamespace(returncode=0, stdout="",
                                                 stderr="")
            ):
                with self.assertRaisesRegex(RuntimeError, "stream build 2:3 failed"):
                    compile_model.build_stream(args, (2, 3), work, dev="npu")


class TestCompileModelMain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = os.path.join(self.tmp.name, "model.onnx")
        from onnx import save
        save(_tiny_model(), self.model)

    def _run_main(self, xclbins, dev="npu"):
        work = tempfile.mkdtemp(dir=self.tmp.name)
        out = os.path.join(self.tmp.name, "out-"
                           + os.path.basename(work) + ".rai")
        seen = {"segments": [], "artifact": None}

        def fake_build_stream(args, seg, workdir, m=64, dev="npu"):
            seen["segments"].append(seg)
            d = os.path.join(workdir, f"seg{seg[0]}_{seg[1]}")
            os.makedirs(d, exist_ok=True)
            xb = os.path.join(d, "design.xclbin")
            ib = os.path.join(d, "insts.bin")
            with open(xb, "wb") as f:
                f.write(xclbins(seg))
            with open(ib, "wb") as f:
                f.write(b"insts-" + str(seg).encode())
            return seg, xb, ib

        def fake_build_artifact(src, xclbin, sdir, out_path, dev_arg, m=64):
            seen["artifact"] = (src, xclbin, sdir, out_path, dev_arg, m)
            with open(out_path, "wb") as f:
                f.write(b"ARTIFACT")
            return {"dev": dev_arg, "source_sha256": "0" * 64}

        buf = io.StringIO()
        with mock.patch.object(compile_model, "build_stream",
                               side_effect=fake_build_stream), \
                mock.patch.object(compile_model.make_artifact,
                                  "build_artifact",
                                  side_effect=fake_build_artifact), \
                contextlib.redirect_stdout(buf):
            compile_model.main(self.model, work, out, jobs=1, dev=dev)
        phases = [json.loads(line)["phase"]
                  for line in buf.getvalue().splitlines()]
        return seen, work, out, phases

    def test_main_success_with_metadata_diff_and_packaging(self):
        base = b"x" * 256

        def xclbins(seg):
            return base if seg == (0, 2) else base[:-2] + b"yy"

        seen, work, out, phases = self._run_main(xclbins)
        self.assertEqual(phases, ["PLANNING", "PLANNED", "STREAM", "STREAM",
                                  "PACKING", "DONE"])
        self.assertEqual(sorted(seen["segments"]), [(0, 2), (2, 3)])
        src, xclbin, sdir, out_path, dev_arg, m = seen["artifact"]
        self.assertEqual((src, out_path, dev_arg, m),
                         (self.model, out, "npu", 64))
        self.assertTrue(xclbin.endswith("seg0_2/design.xclbin"))
        self.assertEqual(os.path.basename(sdir), "streams")
        self.assertEqual(sorted(os.listdir(sdir)), ["seg0_2.bin", "seg2_3.bin"])
        with open(os.path.join(sdir, "seg0_2.bin"), "rb") as f:
            self.assertEqual(f.read(), b"insts-(0, 2)")
        with open(out, "rb") as f:
            self.assertEqual(f.read(), b"ARTIFACT")

    def test_main_npu2_compile_only_target_is_propagated(self):
        seen, _work, _out, _phases = self._run_main(
            lambda _seg: b"z" * 64, dev="npu2")
        self.assertEqual(seen["artifact"][4], "npu2")

    def test_main_rejects_xclbin_size_and_design_differences(self):
        with self.assertRaisesRegex(SystemExit, "xclbin size differs"):
            self._run_main(lambda seg: b"a" * 256 if seg == (0, 2)
                           else b"a" * 255)
        with self.assertRaisesRegex(SystemExit, "different designs"):
            self._run_main(lambda seg: b"a" * 256 if seg == (0, 2)
                           else b"b" * 256)
        with self.assertRaises(SystemExit) as cm:
            self._run_main(lambda _seg: b"a" * 16, dev="bogus")
        self.assertIn("unknown NPU device", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
