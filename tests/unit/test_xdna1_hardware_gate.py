"""OPEN-02 regression tests: the runtime hardware gate.

The configured accelerator device, the selected XRT device and the
artifact target must agree before anything device-shaped happens.
All negative cases run against mocked sysfs trees and a recording
pyxrt fake — no real device is ever opened, and rejected cases must
make zero hardware calls (no xclbin registration, no hardware
context). Vendor backend behaviour is pinned separately.
"""
import os
import tempfile
import unittest

from frigate_xdna.backends.xdna1 import hardware, npu_pipeline

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


def sysfs(pci_by_name):
    """Fake sysfs root with /sys/class/accel/<name>/device/{vendor,device}."""
    root = tempfile.mkdtemp(prefix="fx-hwgate-")
    base = os.path.join(root, "class", "accel")
    os.makedirs(base, exist_ok=True)
    for name, pci in pci_by_name.items():
        if pci is None:
            os.makedirs(os.path.join(base, name, "device"), exist_ok=True)
            continue
        vendor, device = pci.split(":")
        dev = os.path.join(base, name, "device")
        os.makedirs(dev, exist_ok=True)
        with open(os.path.join(dev, "vendor"), "w") as f:
            f.write(f"0x{vendor}\n")
        with open(os.path.join(dev, "device"), "w") as f:
            f.write(f"0x{device}\n")
    return root


class RecordingPyxrt:
    """pyxrt stand-in: records every hardware call, yields canned ids."""

    def __init__(self):
        self.calls = []

    def record(self, what):
        self.calls.append(what)

    def make_module(self):
        rec = self

        class FakeXclbin:
            def __init__(self, path):
                rec.record("xclbin")

            def get_uuid(self):
                return "uuid"

            def get_kernels(self):
                class K:
                    def get_name(self):
                        return "k"

                return [K()]

        class FakeDev:
            def register_xclbin(self, xcl):
                rec.record("register_xclbin")

        class FakeModule:
            xclBOSyncDirection = type(
                "S", (), {"XCL_BO_SYNC_BO_TO_DEVICE": 0,
                          "XCL_BO_SYNC_BO_FROM_DEVICE": 1})
            xclbin = FakeXclbin
            device = staticmethod(
                lambda idx: (rec.record(f"device({idx})"), FakeDev())[1])
            hw_context = staticmethod(
                lambda dev, uuid: rec.record("hw_context"))
            kernel = staticmethod(
                lambda ctx, name: (_ for _ in ()).throw(
                    AssertionError("kernel bind not expected in gate tests")))
            bo = staticmethod(
                lambda *a, **k: (_ for _ in ()).throw(
                    AssertionError("bo not expected in gate tests")))

        return FakeModule()


class HardwareGateTest(unittest.TestCase):
    """hardware.check_ready: fail-closed PCI/target agreement."""

    def test_xdna1_device_accepts_npu_target(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        self.assertEqual(
            hardware.check_ready("npu", "/dev/accel/accel0", root),
            hardware.TARGET_PCI["npu"])

    def test_xdna2_device_accepts_npu2_target(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu2"]})
        self.assertEqual(
            hardware.check_ready("npu2", "/dev/accel/accel0", root),
            hardware.TARGET_PCI["npu2"])

    def test_cross_generation_mismatches_refused(self):
        x1 = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        x2 = sysfs({"accel0": hardware.TARGET_PCI["npu2"]})
        for target, root, device in (
                ("npu2", x1, "/dev/accel/accel0"),   # npu2 artifact, XDNA1 hw
                ("npu", x2, "/dev/accel/accel0")):   # npu artifact, XDNA2 hw
            with self.assertRaises(hardware.HardwareRefused) as ctx:
                hardware.check_ready(target, device, root)
            self.assertEqual(ctx.exception.reason, "MISMATCHED", target)

    def test_missing_device_refused(self):
        root = sysfs({})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", "/dev/accel/accel0", root)
        self.assertEqual(ctx.exception.reason, "MISSING")

    def test_unknown_pci_refused(self):
        root = sysfs({"accel0": "8086:1234"})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", "/dev/accel/accel0", root)
        self.assertEqual(ctx.exception.reason, "UNSUPPORTED")

    def test_unidentifiable_device_refused(self):
        root = sysfs({"accel0": None})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", "/dev/accel/accel0", root)
        self.assertEqual(ctx.exception.reason, "UNIDENTIFIABLE")

    def test_ambiguous_devices_refused(self):
        pci1 = hardware.TARGET_PCI["npu"]
        root = sysfs({"accel0": pci1, "accel1": pci1})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", "/dev/accel/accel0", root)
        self.assertEqual(ctx.exception.reason, "AMBIGUOUS")

    def test_configured_device_not_present_refused(self):
        # another device was configured than the one that exists:
        # never silently fall back to whatever device 0 might be
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", "/dev/accel/accel1", root)
        self.assertEqual(ctx.exception.reason, "MISMATCHED")


class OfflineCompilationTest(unittest.TestCase):
    """Device-free cross-compilation of both targets stays permitted."""

    def test_no_device_defaults_to_npu(self):
        from frigate_xdna.compiler import xdna1
        root = sysfs({})
        self.assertEqual(xdna1.detect_target({"FXDNA_DEVICE": ""}, root),
                         "npu")

    def test_xdna2_target_override_without_device(self):
        from frigate_xdna.compiler import xdna1
        root = sysfs({})
        self.assertEqual(
            xdna1.detect_target({"FXDNA_XDNA1_TARGET": "npu2",
                                 "FXDNA_DEVICE": ""}, root), "npu2")

    def test_xdna2_visible_requires_explicit_opt_in(self):
        # an XDNA2 device alone never auto-selects npu2: the override
        # is the opt-in, and without it selection refuses with the hint
        from frigate_xdna.compiler import xdna1
        from frigate_xdna.errors import FxdnaError
        x2 = sysfs({"accel0": hardware.TARGET_PCI["npu2"]})
        with self.assertRaises(FxdnaError) as ctx:
            xdna1.detect_target({"FXDNA_DEVICE": "/dev/accel/accel0"}, x2)
        self.assertEqual(ctx.exception.error_code, "NOT_READY")
        self.assertIn("FXDNA_XDNA1_TARGET=npu2", ctx.exception.message)


class PipelineGateTest(unittest.TestCase):
    """The NpuPipeline refuses before ANY hardware call."""

    def setUp(self):
        self.rec = RecordingPyxrt()
        self.fake = self.rec.make_module()
        self.old = npu_pipeline.pyxrt
        npu_pipeline.pyxrt = self.fake
        self.addCleanup(setattr, npu_pipeline, "pyxrt", self.old)

    def _pipeline(self, target, sys_root, device="/dev/accel/accel0"):
        import numpy as np

        class FakeP:
            w_elems = 0
            act_elems = 0
            segments = []
            heads = []
            input_size = 320

        return npu_pipeline.NpuPipeline(
            FakeP(), [], b"", "/tmp/opencode/x.bin",
            {}, np.zeros(0, dtype="<u2"), target=target,
            configured_device=device, sys_root=sys_root, dfl_head={})

    def test_rejected_cases_make_zero_hardware_calls(self):
        cases = [
            ("npu2", sysfs({"accel0": hardware.TARGET_PCI["npu"]}),
             "/dev/accel/accel0"),                       # cross-generation
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu2"]}),
             "/dev/accel/accel0"),                       # cross-generation
            ("npu", sysfs({}), "/dev/accel/accel0"),     # missing
            ("npu", sysfs({"accel0": "8086:1234"}),
             "/dev/accel/accel0"),                       # unknown
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu"],
                           "accel1": hardware.TARGET_PCI["npu"]}),
             "/dev/accel/accel0"),                       # ambiguous
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu"]}),
             "/dev/accel/accel1"),                       # configured absent
        ]
        for target, root, device in cases:
            self.rec.calls.clear()
            with self.assertRaises(hardware.HardwareRefused):
                self._pipeline(target, root, device)
            self.assertEqual(
                self.rec.calls, [],
                f"hardware calls on a refused path: {target} {device}")

    def test_accepted_case_reaches_device_once(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        with self.assertRaises(AssertionError):
            # the canned fake cannot complete a full pipeline build
            # (kernel/bo raise), but the gate and the device open must
            # have happened to get there
            self._pipeline("npu", root)
        self.assertEqual(self.rec.calls[:2], ["device(0)", "xclbin"])
        self.assertIn("register_xclbin", self.rec.calls)


if __name__ == "__main__":
    unittest.main()
