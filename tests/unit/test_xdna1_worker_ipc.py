"""Host-only behavioural tests for the XDNA1 worker IPC error paths.

These exercise the real framing, LOAD/INFER validation and failure mapping with
a fake pipeline; no NPU, XRT or onnxruntime is involved.
"""

import json
import os
import socket
import struct
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from frigate_xdna.backends.xdna1 import fxdna_worker_xdna1 as w
from frigate_xdna.backends.xdna1 import hostpass, npu_pipeline


class _Sock:
    """Records frames written by the worker helpers; optionally fails sends."""

    def __init__(self, fail_send=False):
        self.sent = []
        self.fail_send = fail_send

    def sendall(self, data):
        if self.fail_send:
            raise OSError("peer closed")
        self.sent.append(bytes(data))

    def last(self):
        data = self.sent[-1]
        (hlen,) = struct.unpack("!I", data[:4])
        header = json.loads(data[4:4 + hlen])
        return header, data[4 + hlen:]


class _Pipe:
    class_count = 8
    dfl_head = None

    class P:  # noqa: N801 - mimics the plan object
        input_size = 320

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def describe(self):
        return {"cpu_host_passes": ["im2col_img", "maxpool"]}

    def infer_detections(self, x):
        self.calls.append(x.shape)
        if self.error is not None:
            raise self.error
        if self.result is not None:
            return self.result
        return np.zeros((20, 6), np.float32)


def _raw_send(sock, header, payload=b""):
    header = dict(header, protocol_version=1, payload_length=len(payload))
    js = json.dumps(header).encode()
    sock.sendall(struct.pack("!I", len(js)) + js + payload)


def _recv(sock):
    def exact(n):
        buf = b""
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("closed")
            buf += chunk
        return buf

    (hlen,) = struct.unpack("!I", exact(4))
    header = json.loads(exact(hlen))
    return header, exact(header["payload_length"])


class TestWorkerFramingAndShm(unittest.TestCase):
    def test_open_shm_env_cases(self):
        with mock.patch.dict(os.environ, {"FXDNA_SHM_FD": ""}):
            self.assertEqual(w._open_shm(), (None, None))
        with mock.patch.dict(os.environ, {"FXDNA_SHM_FD": "not-an-fd"}):
            self.assertEqual(w._open_shm(), (None, None))
        with tempfile.TemporaryFile() as f:
            f.truncate(16 * 1024 * 1024)
            fd = os.dup(f.fileno())
            with mock.patch.dict(os.environ, {"FXDNA_SHM_FD": str(fd)}):
                mm, mv = w._open_shm()
            self.assertIsNotNone(mm)
            self.assertEqual(len(mv), 16 * 1024 * 1024)
            mv.release()
            mm.close()

    def _pair(self):
        reader, writer = socket.socketpair()
        self.addCleanup(reader.close)
        self.addCleanup(writer.close)
        # A short frame must fail the test even if the peer stays open.
        reader.settimeout(5)
        return reader, writer

    def test_read_frame_rejects_malformed_and_closed_streams(self):
        def bufs():
            return (bytearray(4), bytearray(64), bytearray(0))

        for prefix in (
            struct.pack("!I", 0),
            struct.pack("!I", w.MAX_HEADER + 1),
        ):
            a, b = self._pair()
            b.sendall(prefix)
            rb = bufs()
            with self.assertRaises(w._FrameError):
                w._read_frame(a, *rb)
        for plen in (-1, 17 * 1024 * 1024):
            a, b = self._pair()
            js = json.dumps({"payload_length": plen}).encode()
            b.sendall(struct.pack("!I", len(js)) + js)
            rb = bufs()
            with self.assertRaises(w._FrameError):
                w._read_frame(a, *rb)

        # Payload larger than the reusable input buffer reallocates it.
        a, b = self._pair()
        _raw_send(b, {"message_type": "X"}, b"12345678")
        header, plen, payload, in_buf = w._read_frame(
            a, bytearray(4), bytearray(512), bytearray(2))
        self.assertEqual((header["message_type"], plen, bytes(payload)),
                         ("X", 8, b"12345678"))
        self.assertEqual(len(in_buf), 8)

        # Truncated payload (peer closes mid-frame) and clean EOF return None.
        a, b = self._pair()
        js = json.dumps({"payload_length": 8}).encode()
        b.sendall(struct.pack("!I", len(js)) + js + b"123")
        b.close()
        self.assertIsNone(w._read_frame(
            a, bytearray(4), bytearray(64), bytearray(16)))
        a, b = self._pair()
        b.close()
        self.assertIsNone(w._read_frame(
            a, bytearray(4), bytearray(64), bytearray(16)))
        small = bytearray(4)
        with self.assertRaisesRegex(ConnectionError, "peer closed"):
            w.recv_into_buf(a, small, 4)

    def test_serve_loop_frame_error_exits_2_and_eof_exits_0(self):
        a, b = self._pair()
        b.sendall(struct.pack("!I", 0))
        rc = w._serve_loop(a, None, bytearray(w.MAX_HEADER), bytearray(4),
                           bytearray(0), (None, 0, None, 0))
        self.assertEqual(rc, 2)
        a2, b2 = self._pair()
        b2.close()
        rc = w._serve_loop(a2, None, bytearray(w.MAX_HEADER), bytearray(4),
                           bytearray(0), (None, 0, None, 0))
        self.assertEqual(rc, 0)


class TestWorkerDispatch(unittest.TestCase):
    def _load_state(self, pipe=None):
        pipe = pipe or _Pipe()
        shape = (1, 3, pipe.P.input_size, pipe.P.input_size)
        return (pipe, 7, shape, 3 * 320 * 320 * 4)

    def test_dispatch_status_unknown_shutdown(self):
        sock = _Sock()
        base = {"request_id": 1, "worker_generation": 0}
        rc, state, in_buf = w._dispatch_msg(
            sock, {"message_type": "STATUS"}, 0, b"", base, None,
            bytearray(0), (None, 0, (1, 3, 320, 320), 1))
        self.assertIsNone(rc)
        self.assertEqual(sock.last()[0]["error_code"], "MODEL_NOT_PREPARED")
        w._dispatch_msg(
            sock, {"message_type": "STATUS"}, 0, b"", base, None,
            bytearray(0), self._load_state())
        self.assertNotIn("error_code", sock.last()[0])
        rc, _, _ = w._dispatch_msg(
            sock, {"message_type": "WHAT"}, 0, b"", base, None,
            bytearray(0), self._load_state())
        self.assertIsNone(rc)
        self.assertEqual(sock.last()[0]["error_code"], "INVALID_ARGS")
        rc, _, _ = w._dispatch_msg(
            sock, {"message_type": "SHUTDOWN"}, 0, b"", base, None,
            bytearray(0), self._load_state())
        self.assertEqual(rc, 0)
        self.assertEqual(sock.last()[0]["message_type"], "STATUS")
        rc, _, _ = w._dispatch_msg(
            _Sock(fail_send=True), {"message_type": "SHUTDOWN"}, 0, b"", base,
            None, bytearray(0), self._load_state())
        self.assertEqual(rc, 0)

    def test_load_validation_and_failures(self):
        base = {"request_id": 2, "worker_generation": 0}
        state0 = (None, 0, (1, 3, 320, 320), 3 * 320 * 320 * 4)
        sock = _Sock()
        # runtime unavailable path
        with mock.patch.object(w, "npu_pipeline", None):
            rc, _, _ = w._handle_load(sock, {}, base, None, bytearray(0),
                                      state0)
        self.assertEqual((rc, sock.last()[0]["error_code"]),
                         (None, "WORKER_ENV"))
        # missing args
        rc, _, _ = w._handle_load(sock, {"artifact_path": ""}, base, None,
                                  bytearray(0), state0)
        self.assertEqual(sock.last()[0]["error_code"], "INVALID_ARGS")
        hdr = {"artifact_path": "/art.rai", "class_count": 8,
               "worker_generation": 7}
        for exc, code, want_rc in (
            (npu_pipeline.NpuTimeout("hung"), "DEVICE_FAULT", 3),
            (npu_pipeline.DeviceRefused("bad"), "UNSUPPORTED_DEVICE", None),
            (ValueError("bad artifact"), "INVALID_MODEL", None),
        ):
            with mock.patch.object(
                    w.npu_pipeline.NpuPipeline, "from_artifact",
                    side_effect=exc):
                rc, st, _ = w._handle_load(sock, hdr, base, None,
                                           bytearray(0), state0)
            self.assertEqual((rc, sock.last()[0]["error_code"]),
                             (want_rc, code))
            self.assertIsNone(st[0])
        # head channel mismatch
        pipe = _Pipe()
        pipe.class_count = 5
        with mock.patch.object(w.npu_pipeline.NpuPipeline, "from_artifact",
                               return_value=(pipe, {})):
            rc, st, _ = w._handle_load(
                sock, {"artifact_path": "/a", "class_count": 4}, base, None,
                bytearray(0), state0)
        self.assertEqual(sock.last()[0]["error_code"], "INVALID_MODEL")
        self.assertEqual(sock.last()[0]["error_message"],
                         "artifact head has 9 channels, class_count 4 needs 8")
        # success: buffers grow to the model input, LOADED reply, native tag
        for dfl in (None, {"class_count": 8}):
            pipe = _Pipe()
            pipe.dfl_head = dfl
            with mock.patch.object(
                    w.npu_pipeline.NpuPipeline, "from_artifact",
                    return_value=(pipe, {})):
                rc, st, in_buf = w._handle_load(
                    sock, hdr, base, memoryview(b""), bytearray(0), state0)
            self.assertIsNone(rc)
            self.assertIs(st[0], pipe)
            self.assertEqual(st[1], 7)
            self.assertEqual(len(in_buf), 3 * 320 * 320 * 4)
            reply = sock.last()[0]
            self.assertEqual(reply["state"], "LOADED")
            self.assertTrue(reply["shm_ready"])
            tag = ("head_decode_native_dfl" if dfl
                   else "head_decode_onnxruntime")
            self.assertIn(tag, reply["explicit_cpu_work"])

    def test_infer_view_validation(self):
        expect_shape, expect_bytes = (1, 3, 2, 2), 48
        spec = {"shape": [1, 3, 2, 2], "dtype": "float32"}
        mv48 = memoryview(bytes(48))
        mv64 = memoryview(bytes(64))
        bad_dtype = {"tensor_spec": {"shape": [1, 3, 2, 2], "dtype": "int8"}}
        bad_shape = {"tensor_spec": {"shape": [1, 3, 4, 4],
                                     "dtype": "float32"}}
        with self.assertRaisesRegex(ValueError, "unsupported dtype"):
            w._resolve_infer_view(bad_dtype, 48, mv48, None, expect_shape,
                                  expect_bytes)
        with self.assertRaisesRegex(ValueError, "shape"):
            w._resolve_infer_view(bad_shape, 48, mv48, None, expect_shape,
                                  expect_bytes)
        mv44 = memoryview(bytes(44))
        with self.assertRaisesRegex(ValueError, "byte count"):
            w._resolve_infer_view({"tensor_spec": spec}, 44, mv44, None,
                                  expect_shape, expect_bytes)
        same = w._resolve_infer_view({"tensor_spec": spec}, 48, mv48, None,
                                     expect_shape, expect_bytes)
        self.assertEqual(bytes(same[1]), bytes(48))
        shm_hdr = {"tensor_spec": spec, "shm_length": expect_bytes}
        with self.assertRaisesRegex(ValueError, "shared-memory INFER"):
            w._resolve_infer_view(shm_hdr, 0, b"", None, expect_shape,
                                  expect_bytes)
        mv4 = memoryview(bytes(4))
        with self.assertRaisesRegex(ValueError, "shared-memory INFER"):
            w._resolve_infer_view(shm_hdr, 4, mv4, mv48, expect_shape,
                                  expect_bytes)
        for bad in (-1, 65):
            hdr = {"tensor_spec": spec, "shm_length": bad}
            with self.assertRaisesRegex(ValueError, "shm_length"):
                w._resolve_infer_view(hdr, 0, b"", mv64, expect_shape,
                                      expect_bytes)
        for bad in (47, 49):
            hdr = {"tensor_spec": spec, "shm_length": bad}
            with self.assertRaisesRegex(ValueError, "byte count"):
                w._resolve_infer_view(hdr, 0, b"", mv64, expect_shape,
                                      expect_bytes)
        shape, mv = w._resolve_infer_view(shm_hdr, 0, b"", mv48, expect_shape,
                                          expect_bytes)
        self.assertEqual((shape, len(mv)), (expect_shape, 48))

    def test_infer_error_paths_and_success(self):
        spec = {"shape": [1, 3, 2, 2], "dtype": "float32"}
        hdr = {"worker_generation": 7, "tensor_spec": spec}
        base = {"request_id": 5, "worker_generation": 7}
        payload = memoryview(bytes(48))
        shape, expect_bytes = (1, 3, 2, 2), 48

        def call(pipe, header=hdr):
            sock = _Sock()
            state = (pipe, 7, shape, expect_bytes)
            rc = w._handle_infer(sock, header, 48, payload, base, None, state)
            return rc, sock

        rc, sock = call(_Pipe())
        self.assertEqual(sock.last()[0]["message_type"], "RESULT")
        self.assertEqual(len(sock.last()[1]), w.RESULT_BYTES)
        self.assertIsNone(rc)
        rc, sock = call(_Pipe(), {"worker_generation": 6,
                                  "tensor_spec": spec})
        self.assertEqual(sock.last()[0]["error_code"], "INVALID_ARGS")
        rc, sock = call(None)
        self.assertEqual(sock.last()[0]["error_code"], "INVALID_ARGS")
        rc, sock = call(_Pipe(result=np.full((20, 6), np.nan, np.float32)))
        self.assertEqual((rc, sock.last()[0]["error_code"]),
                         (3, "DEVICE_FAULT"))
        rc, sock = call(_Pipe(result=np.zeros((2, 6), np.float32)))
        self.assertEqual((rc, sock.last()[0]["error_code"]),
                         (None, "INVALID_RESULT"))
        for exc, code, want_rc in (
            (hostpass.NonFiniteOutput("nan"), "DEVICE_FAULT", 3),
            (ValueError("bad tensor"), "INVALID_TENSOR", None),
            (npu_pipeline.NpuTimeout("slow"), "DEVICE_FAULT", 3),
            (RuntimeError("boom"), "INFER_FAILED", None),
        ):
            rc, sock = call(_Pipe(error=exc))
            self.assertEqual((rc, sock.last()[0]["error_code"]),
                             (want_rc, code))

    def test_main_serves_status_and_shutdown_with_shm(self):
        with tempfile.TemporaryFile() as f:
            f.truncate(16 * 1024 * 1024)
            fd = os.dup(f.fileno())
            parent, child = socket.socketpair()
            self.addCleanup(parent.close)
            self.addCleanup(child.close)
            ready = threading.Event()
            result = {}

            def serve():
                ready.set()
                result["rc"] = w.main(["--fd", str(child.detach())])

            with mock.patch.dict(os.environ, {"FXDNA_SHM_FD": str(fd)}):
                t = threading.Thread(target=serve, daemon=True)
                t.start()
                ready.wait(5)
                parent.settimeout(10)
                _raw_send(parent, {"message_type": "STATUS", "request_id": 1})
                hdr, _ = _recv(parent)
                self.assertEqual(hdr["message_type"], "STATUS")
                self.assertEqual(hdr["error_code"], "MODEL_NOT_PREPARED")
                _raw_send(parent, {"message_type": "SHUTDOWN",
                                   "request_id": 2})
                self.assertEqual(_recv(parent)[0]["message_type"], "STATUS")
                t.join(10)
            self.assertFalse(t.is_alive())
            self.assertEqual(result["rc"], 0)
            self.assertEqual(parent.recv(1), b"")


if __name__ == "__main__":
    unittest.main()
