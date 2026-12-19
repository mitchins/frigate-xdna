"""Hardware-free behavioural tests for the XDNA1 NPU pipeline.

A tiny real ONNX model is planned, packed as an artifact, and loaded through
NpuPipeline.from_artifact/from_model using a fake pyxrt module and a fake device.
No NPU, XRT, or onnxruntime is needed.
"""

import contextlib
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from frigate_xdna.backends.xdna1 import npu_pipeline, plan_io, plan_model

TINY = "tiny-model.onnx"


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
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        inits,
    )
    return shape_inference.infer_shapes(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    )


class _FakeBO:
    host_only = 1
    cacheable = 2

    def __init__(self, made, nbytes, flags, gid):
        self.nbytes = nbytes
        self.flags = flags
        self.gid = gid
        self.buf = bytearray(nbytes)
        self.writes = []
        self.syncs = []
        made.bos.append(self)

    def write(self, data, off=0):
        raw = bytes(data)
        self.buf[off:off + len(raw)] = raw
        self.writes.append((len(raw), off))

    def sync(self, direction, size=0, offset=0):
        self.syncs.append((direction, size, offset))

    def map(self):
        return memoryview(self.buf)


class _FakeRun:
    def __init__(self, made, k):
        self.k = k
        self.args = {}
        self.started = 0
        self.wait_state = 0
        self.wait_exc = None
        self.start_exc = None
        made.runs.append(self)

    def set_arg(self, i, arg):
        self.args[i] = arg

    def start(self):
        self.started += 1
        if self.start_exc is not None:
            raise self.start_exc

    def wait(self, ms):
        if self.wait_exc is not None:
            raise self.wait_exc
        return self.wait_state

    def state(self):
        return 7


def _make_pyxrt():
    mod = types.ModuleType("pyxrt")
    made = SimpleNamespace(bos=[], runs=[], xclbins=[])

    class SyncDir:
        XCL_BO_SYNC_BO_TO_DEVICE = 1
        XCL_BO_SYNC_BO_FROM_DEVICE = 2

    class Xclbin:
        def __init__(self, path):
            self.path = path
            made.xclbins.append(self)

        def get_uuid(self):
            return 1234

        def get_kernels(self):
            return [SimpleNamespace(get_name=lambda: "kernel")]

    class Kernel:
        def __init__(self, ctx, name):
            self.name = name

        def group_id(self, i):
            return i

    class Device:
        def __init__(self):
            self.xclbins = []

        def register_xclbin(self, xcl):
            self.xclbins.append(xcl)

    class BO(_FakeBO):
        def __init__(self, dev, nbytes, flags, gid=0):
            super().__init__(made, nbytes, flags, gid)

    class Run(_FakeRun):
        def __init__(self, k):
            super().__init__(made, k)

    mod.xclBOSyncDirection = SyncDir
    mod.ert_cmd_state = SimpleNamespace(ERT_CMD_STATE_COMPLETED=0)
    mod.xclbin = Xclbin
    mod.hw_context = lambda dev, uuid: SimpleNamespace(uuid=uuid)
    mod.kernel = Kernel
    mod.bo = BO
    mod.run = Run
    mod.Device = Device
    return mod, made


class _FakeHP:
    def __init__(self, plan_obj, a16):
        self.plan_obj = plan_obj
        self.a16 = a16
        self.calls = []
        self.checked = []
        self.dfl_head = None
        self.unpacked = {}
        self.decode_result = None
        self.decode_kwargs = None

    def prepare_dfl_head(self, d):
        self.dfl_head = d

    def run(self, hp, img_chw=None):
        self.calls.append(("run", hp.kind, img_chw is not None))

    def run_planes_img_chw_checked(self, hp, img):
        self.calls.append(("checked", hp.kind))
        self.checked.append((hp.kind, img.shape))

    def unpack(self, name):
        return self.unpacked.get(name, np.zeros(4, np.float32))

    def decode_dfl_heads(self, **kw):
        self.decode_kwargs = kw
        if self.decode_result is not None:
            return self.decode_result
        return np.zeros((kw["max_det"], 6), np.float32)


class _FakeHead:
    def __init__(self, channels=80, raw=None):
        self.channels = channels
        self.raw = raw
        self.inputs = []

    def get_outputs(self):
        return [SimpleNamespace(shape=[1, 4 + self.channels, 10])]

    def get_inputs(self):
        return self.inputs or [SimpleNamespace(name="c2")]

    def run(self, _names, ins):
        self.inputs = list(ins)
        if self.raw is not None:
            return [self.raw]
        return [np.zeros((1, 4 + self.channels, 10), np.float32)]


class _FakeExec:
    def __init__(self, plan_obj, model, fp32=False):
        self.plan_obj = plan_obj
        self.fp32 = fp32
        self.arena = np.zeros(int(plan_obj.act_elems), np.float32)
        self.img = None
        self.calls = []

    def im2col_img(self, hp):
        self.calls.append(("im2col_img", hp.kind))

    def planes_img(self, hp):
        self.calls.append(("planes_img", hp.kind))
        n = hp.info["pix"] * 32
        self.arena[hp.info["E"]:hp.info["E"] + n] = 0.5

    def planes(self, hp):
        self.calls.append(("planes", hp.kind))

    def host_map(self, hp):
        self.calls.append(("host_map", hp.kind))

    def get(self, name):
        return np.zeros((4, 4, 3), np.float32)


class TestNpuPipelineBehaviour(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.model = _tiny_model()
        self.model_path = os.path.join(self.tmp.name, TINY)
        onnx.save(self.model, self.model_path)
        self.P = plan_model.build(self.model, 64)
        self.assertEqual(plan_model.check(self.P), [])
        self.assertEqual(self.P.segments, [(0, 2), (2, 3)])
        self.streams = {(a, b): bytes([i + 1]) * 8
                        for i, (a, b) in enumerate(self.P.segments)}

    @contextlib.contextmanager
    def fake_env(self):
        pyxrt, made = _make_pyxrt()
        dev = pyxrt.Device()
        with mock.patch.dict(sys.modules, {"pyxrt": pyxrt}), \
                mock.patch.object(npu_pipeline, "open_device",
                                  side_effect=lambda p, t: dev), \
                mock.patch.object(npu_pipeline.hostpass, "HostPasses", _FakeHP):
            yield pyxrt, made, dev

    def _artifact(self, **over):
        manifest = {
            "dev": "npu",
            "plan": plan_io.runtime_plan(self.P, self.P.head_tensors),
            "layers": len(self.P.layers),
            "sizes": {"weights_elems": int(self.P.w_elems),
                      "arena_elems": int(self.P.act_elems)},
            "dfl_head": {"class_count": 3, "scales": []},
        }
        path = os.path.join(self.tmp.name, "model.rai")
        streams = dict(self.streams)
        weights = plan_model.weights_blob(self.P)
        xclbin = b"xclbin-bytes"
        head = b"head-onnx-bytes"
        manifest.update(over.pop("manifest", {}))
        streams = over.pop("streams", streams)
        weights = over.pop("weights", weights)
        plan_io.pack(path, manifest, xclbin, streams, weights, head)
        return path

    def _pipe(self, env, **over):
        path = self._artifact(**over)
        pipe, manifest = npu_pipeline.NpuPipeline.from_artifact(
            path, wait_timeout_ms=1234)
        return pipe, manifest

    def test_from_artifact_builds_buffers_runs_and_describes(self):
        with self.fake_env() as (_pyxrt, made, dev):
            pipe, manifest = self._pipe({})
            self.assertEqual(len(dev.xclbins), 1)
            # Buffers: A, W, C plus one cacheable stream buffer per segment.
            self.assertEqual(len(made.bos), 3 + len(self.P.segments))
            self.assertEqual(made.bos[0].nbytes, self.P.a_elems * 2)
            self.assertEqual(made.bos[1].nbytes, self.P.w_elems * 2)
            self.assertEqual(made.bos[2].nbytes, self.P.act_elems * 2)
            self.assertEqual(len(made.runs), len(self.P.segments))
            self.assertEqual(sorted(pipe.runs), self.P.segments)
            self.assertEqual(set(pipe.seg_ms), set(self.P.segments))
            self.assertEqual(len(pipe._exec_ops), 4)
            self.assertEqual(pipe._exec_ops[1], ("npu", (0, 2)))
            self.assertEqual(pipe._exec_ops[3], ("npu", (2, 3)))
            self.assertEqual(pipe.class_count, 3)
            self.assertEqual(pipe.timeout_ms, 1234)
            desc = pipe.describe()
            self.assertEqual(desc["npu_segments"],
                             [{"layers": [0, 2], "count": 2},
                              {"layers": [2, 3], "count": 1}])
            self.assertEqual(desc["cpu_host_passes"], ["im2col_img", "maxpool"])
            self.assertTrue(desc["cpu_head_decode"].startswith("native C"))
            self.assertAlmostEqual(desc["arena_mb"], pipe.n * 2 / 1e6,
                                   places=1)
            self.assertAlmostEqual(desc["weights_mb"],
                                   self.P.w_elems * 2 / 1e6, places=1)
            self.assertIn("format", manifest)

    def test_from_artifact_rejects_missing_stream_and_bad_weights(self):
        with self.fake_env():
            path = self._artifact(streams={})
            with self.assertRaisesRegex(ValueError, "artifact lacks the stream"):
                npu_pipeline.NpuPipeline.from_artifact(path)
            bad_w = plan_model.weights_blob(self.P)[:-1]
            path = self._artifact(weights=bad_w)
            with self.assertRaisesRegex(ValueError, "weights hold"):
                npu_pipeline.NpuPipeline.from_artifact(path)

    def test_from_artifact_without_dfl_head_uses_ort_session_path(self):
        captured = {}

        def fake_ensure(self):
            session = _FakeHead(channels=5)
            captured["session"] = session
            self._head_session = session
            return session

        path = self._artifact(manifest={"dfl_head": None})
        with self.fake_env(), \
                mock.patch.object(npu_pipeline.NpuPipeline,
                                  "_ensure_head_session", fake_ensure):
            pipe, manifest = npu_pipeline.NpuPipeline.from_artifact(path)
            self.assertIs(pipe.head, captured["session"])
            self.assertEqual(pipe.class_count, 5)
            self.assertIsNone(manifest["dfl_head"])
            self.assertTrue(pipe.describe()["cpu_head_decode"].startswith(
                "onnxruntime"))

    def test_dispatch_success_timeout_and_fault_latching(self):
        with self.fake_env() as (_pyxrt, made, _dev):
            pipe, _ = self._pipe({})
            pipe._dispatch((0, 2))
            self.assertEqual(len(pipe.seg_ms[(0, 2)]), 1)
            # Non-completed completion state -> NpuTimeout + latch.
            made.runs[0].wait_state = 9
            with self.assertRaisesRegex(npu_pipeline.NpuTimeout,
                                        "did not complete"):
                pipe._dispatch((0, 2))
            with self.assertRaises(npu_pipeline.NpuTimeout):
                pipe._dispatch((2, 3))
            x = np.zeros((1, 3, 64, 64), np.float32)
            noop = lambda *_a: None  # noqa: E731
            with self.assertRaises(npu_pipeline.NpuTimeout):
                pipe._run_compiled(x)
            with self.assertRaises(npu_pipeline.NpuTimeout):
                pipe._run_steps(x, noop)
        # wait() raising and start() raising both latch a fault.
        for attr in ("wait_exc", "start_exc"):
            with self.fake_env() as (_pyxrt, made, _dev):
                pipe, _ = self._pipe({})
                setattr(made.runs[0], attr, RuntimeError("boom"))
                with self.assertRaisesRegex(npu_pipeline.NpuTimeout,
                                            "may still be running"):
                    pipe._dispatch((0, 2))
                self.assertTrue(pipe._fault)

    def test_infer_detections_dfl_path_and_head_inputs(self):
        x = np.zeros((1, 3, 64, 64), np.float32)
        with self.fake_env() as (_pyxrt, made, _dev):
            pipe, _ = self._pipe({})
            out = pipe.infer_detections(
                x, score_threshold=0.3, nms_iou=0.4, max_detections=7)
            self.assertEqual(out.shape, (7, 6))
            self.assertEqual(pipe.hp.checked[0][0], "im2col_img")
            self.assertEqual(pipe.hp.decode_kwargs,
                             {"score_thr": 0.3, "nms_iou": 0.4, "max_det": 7})
            self.assertEqual(made.runs[0].started, 1)
            self.assertEqual(made.runs[1].started, 1)
            # Head syncs are issued after all ops.
            froms = [s for s in made.bos[2].syncs if s[0] == 2]
            self.assertGreaterEqual(len(froms), len(pipe._head_syncs) + 1)
            # Non-Dfl native head inputs: unpack called for each head input.
            pipe.dfl_head = None
            pipe._head_session = _FakeHead(channels=80,
                                           raw=np.zeros((1, 84, 2100), np.float32))
            pipe.hp.unpacked = {name: np.full(4, 2.0, np.float32)
                                for name in ("c2",)}
            heads = pipe.head_inputs_native(x)
            self.assertIn("c2", heads)
            np.testing.assert_array_equal(heads["c2"], np.full(4, 2.0))

    def test_infer_raw_and_non_dfl_infer_detections_and_infer(self):
        x = np.zeros((1, 3, 64, 64), np.float32)
        with self.fake_env() as (_pyxrt, _made, _dev):
            pipe, _ = self._pipe({})
            pipe.dfl_head = None
            pipe._head_session = _FakeHead(channels=80,
                                           raw=np.zeros((1, 84, 2100), np.float32))
            raw = pipe.infer_raw(x)
            self.assertEqual(raw.shape, (1, 84, 2100))
            with mock.patch.object(
                    pipe, "infer_raw",
                    return_value=np.zeros((1, 84, 2100), np.float32)):
                det = pipe.infer_detections(x)
                self.assertEqual(det.shape, (20, 6))
                with mock.patch.object(
                        npu_pipeline.postproc, "post_process_nms_yolo",
                        return_value=np.zeros((20, 6), np.float32)) as pp:
                    out = pipe.infer(x, threshold=0.4)
                    self.assertEqual(out.shape, (20, 6))
                    self.assertEqual(pp.call_args[0][1:], (64, 64, 0.4))

    def test_infer_detections_rejects_nonfinite(self):
        x = np.full((1, 3, 64, 64), np.nan, np.float32)
        with self.fake_env():
            pipe, _ = self._pipe({})
            pipe.dfl_head = None
            pipe._head_session = _FakeHead(channels=80)
            with self.assertRaisesRegex(ValueError, "NaN/Inf"):
                pipe.infer_detections(x)

    def test_host_native_and_run_host_op_syncs(self):
        x = np.zeros((1, 3, 64, 64), np.float32)
        img_chw = x[0]
        with self.fake_env() as (_pyxrt, made, _dev):
            pipe, _ = self._pipe({})
            hp_img = pipe.P.steps[0][1]
            hp_max = pipe.P.steps[3][1]
            pipe._host_native(hp_img, x)
            self.assertEqual(pipe.hp.calls[-1], ("run", "im2col_img", True))
            pipe._host_native(hp_max, x)
            self.assertEqual(pipe.hp.calls[-1], ("run", "maxpool", False))
            # Generic source sync + destination syncs on the C buffer.
            n_before = len(made.bos[2].syncs)
            pipe._run_host_op(hp_max, img_chw, False, (64, 128), [(32, 256)])
            self.assertEqual(made.bos[2].syncs[n_before:],
                             [(2, 64, 128), (1, 32, 256)])
            pipe._run_host_op(hp_img, img_chw, True, None, [(16, 0)])
            self.assertEqual(pipe.hp.checked[-1][0], "im2col_img")
            self.assertEqual(made.bos[2].syncs[-1], (1, 16, 0))

    def test_run_steps_and_numpy_reference_paths(self):
        x = np.zeros((1, 3, 64, 64), np.float32)
        with self.fake_env() as (_pyxrt, made, _dev):
            pipe, _ = self._pipe({})
            seen = []

            def host_cb(hp, img):
                seen.append((hp.kind, img.shape))

            pipe._run_steps(x, host_cb)
            self.assertEqual(seen, [("im2col_img", x.shape),
                                    ("maxpool", x.shape)])
            self.assertEqual(made.runs[0].started, 1)
            self.assertEqual(made.runs[1].started, 1)
            # compare path without attach_exec is refused
            with self.assertRaisesRegex(RuntimeError, "attach_exec"):
                pipe.infer_raw_numpy(x)
            fake_ex = _FakeExec(pipe.P, {})
            with mock.patch.object(npu_pipeline.plan_exec, "Exec",
                                   return_value=fake_ex):
                pipe.attach_exec({})
            self.assertIs(pipe._ex, fake_ex)
            # Direct numpy host branches: im2col_img, planes_img, generic.
            hp_img = pipe.P.steps[0][1]
            pipe._host_numpy(hp_img, x)
            self.assertIn(("im2col_img", "im2col_img"), fake_ex.calls)
            hp_planes_img = SimpleNamespace(
                kind="planes_img", src=None, dst=None,
                info={"pix": 16, "E": 0, "O": 4096, "pitch": 32},
            )
            fake_ex.arena[:] = 0.25
            pipe._host_numpy(hp_planes_img, x)
            self.assertIn(("planes_img", "planes_img"), fake_ex.calls)
            self.assertTrue((pipe.a16[0:512] != 0).any())
            hp_max = pipe.P.steps[3][1]
            fake_ex.arena[:] = 0.0
            pipe._host_numpy(hp_max, x)
            self.assertIn(("host_map", "maxpool"), fake_ex.calls)
            # Full numpy reference path with a fake head.
            pipe._head_session = _FakeHead(
                channels=2, raw=np.zeros((1, 4 + 2, 2), np.float32))
            out = pipe.infer_raw_numpy(x)
            self.assertEqual(out.shape, (1, 6, 2))

    def test_from_model_builds_pipeline(self):
        stream_dir = os.path.join(self.tmp.name, "streams")
        os.makedirs(stream_dir)
        for (a, b), data in self.streams.items():
            with open(os.path.join(stream_dir, f"seg{a}_{b}.bin"), "wb") as f:
                f.write(data)
        session = _FakeHead(channels=5)

        def fake_ensure(self):
            self._head_session = session
            return session

        with self.fake_env() as (_pyxrt, _made, dev), \
                mock.patch.object(npu_pipeline.NpuPipeline,
                                  "_ensure_head_session", fake_ensure):
            pipe = npu_pipeline.NpuPipeline.from_model(
                self.model_path, os.path.join(self.tmp.name, "x.clbin"),
                stream_dir, wait_timeout_ms=77, m=64, target="npu")
            self.assertEqual(pipe.timeout_ms, 77)
            self.assertEqual(len(dev.xclbins), 1)
            self.assertEqual(pipe.describe()["npu_segments"],
                             [{"layers": [0, 2], "count": 2},
                              {"layers": [2, 3], "count": 1}])
            self.assertIs(pipe._head_session, session)


if __name__ == "__main__":
    unittest.main()
