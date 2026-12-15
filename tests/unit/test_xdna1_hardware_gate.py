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


BDFS = {"accel0": "0000:c3:00.1", "accel1": "0000:c4:00.1"}

_NODE_DIRS = []


def absent_node() -> str:
    """A configured-device path named accel0 that does not exist, even
    on a host that has the real device."""
    d = node()
    import shutil
    shutil.rmtree(os.path.dirname(d))
    return d


def node(name="accel0"):
    """A configured-device path that exists and is accessible, with the
    basename the sysfs device is matched on. The gate refuses a node
    that is absent or inaccessible, so accepted-path tests need one."""
    import tempfile
    d = tempfile.mkdtemp(prefix="fx-hwnode-")
    path = os.path.join(d, name)
    with open(path, "wb"):
        pass
    os.chmod(path, 0o666)
    _NODE_DIRS.append(d)
    return path


def sysfs(pci_by_name):
    """Fake sysfs root: /sys/class/accel/<name>/device is a symlink to
    the PCI device directory (as on a real host), so both the PCI id and
    the BDF are readable."""
    root = tempfile.mkdtemp(prefix="fx-hwgate-")
    base = os.path.join(root, "class", "accel")
    os.makedirs(base, exist_ok=True)
    for name, pci in pci_by_name.items():
        if pci is None:
            os.makedirs(os.path.join(base, name, "device"), exist_ok=True)
            continue
        vendor, device = pci.split(":")
        bdf = BDFS.get(name, f"0000:c{len(BDFS) + 5:02x}:00.1")
        domain = "0000:00"
        dev = os.path.join(root, "devices", f"pci{domain}", bdf)
        os.makedirs(dev, exist_ok=True)
        with open(os.path.join(dev, "vendor"), "w") as f:
            f.write(f"0x{vendor}\n")
        with open(os.path.join(dev, "device"), "w") as f:
            f.write(f"0x{device}\n")
        link = os.path.join(base, name, "device")
        os.makedirs(os.path.dirname(link), exist_ok=True)
        os.symlink(os.path.relpath(dev, os.path.dirname(link)), link)
    return root


class RecordingPyxrt:
    """pyxrt stand-in: records every hardware call, yields canned ids.

    xrt_devices / xrt_bdf script what XRT reports: the number of
    enumerated devices and the BDF of device 0.
    """

    def __init__(self, xrt_devices=1, xrt_bdf="c3:00.1"):
        self.calls = []
        self.xrt_devices = xrt_devices
        self.xrt_bdf = xrt_bdf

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

            def get_info(self, what):
                rec.record("get_info")
                return rec.xrt_bdf

        class FakeInfo:
            bdf = "bdf"

        class FakeModule:
            xclBOSyncDirection = type(
                "S", (), {"XCL_BO_SYNC_BO_TO_DEVICE": 0,
                          "XCL_BO_SYNC_BO_FROM_DEVICE": 1})
            xrt_info_device = FakeInfo
            xclbin = FakeXclbin
            device = staticmethod(
                lambda idx: (rec.record(f"device({idx})"), FakeDev())[1])
            enumerate_devices = staticmethod(lambda: rec.xrt_devices)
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
            hardware.check_ready("npu", node(), root),
            hardware.TARGET_PCI["npu"])

    def test_xdna2_device_accepts_npu2_target(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu2"]})
        self.assertEqual(
            hardware.check_ready("npu2", node(), root),
            hardware.TARGET_PCI["npu2"])

    def test_cross_generation_mismatches_refused(self):
        x1 = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        x2 = sysfs({"accel0": hardware.TARGET_PCI["npu2"]})
        for target, root, device in (
                ("npu2", x1, node()),   # npu2 artifact, XDNA1 hw
                ("npu", x2, node())):   # npu artifact, XDNA2 hw
            with self.assertRaises(hardware.HardwareRefused) as ctx:
                hardware.check_ready(target, device, root)
            self.assertEqual(ctx.exception.reason, "MISMATCHED", target)

    def test_missing_device_refused(self):
        root, dev = sysfs({}), node()
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", dev, root)
        self.assertEqual(ctx.exception.reason, "MISSING")

    def test_unknown_pci_refused(self):
        root, dev = sysfs({"accel0": "8086:1234"}), node()
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", dev, root)
        self.assertEqual(ctx.exception.reason, "UNSUPPORTED")

    def test_unidentifiable_device_refused(self):
        root, dev = sysfs({"accel0": None}), node()
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", dev, root)
        self.assertEqual(ctx.exception.reason, "UNIDENTIFIABLE")

    def test_ambiguous_devices_refused(self):
        pci1 = hardware.TARGET_PCI["npu"]
        root, dev = sysfs({"accel0": pci1, "accel1": pci1}), node()
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", dev, root)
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

    def _pipeline(self, target, sys_root, device=None):
        import numpy as np

        device = device or node()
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
             node()),                                   # cross-generation
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu2"]}),
             node()),                                   # cross-generation
            ("npu", sysfs({}), node()),                 # missing device
            ("npu", sysfs({"accel0": "8086:1234"}),
             node()),                                   # unknown
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu"],
                           "accel1": hardware.TARGET_PCI["npu"]}),
             node()),                                   # ambiguous
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu"]}),
             node("accel1")),                           # configured absent
            ("npu", sysfs({"accel0": hardware.TARGET_PCI["npu"]}),
             absent_node()),                           # node not passed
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
            # (kernel/bo raise), but both gates, the device open and
            # the identity check must have happened to get there
            self._pipeline("npu", root)
        self.assertEqual(self.rec.calls[:3],
                         ["device(0)", "get_info", "xclbin"])
        self.assertIn("register_xclbin", self.rec.calls)

    def _install(self, **kw):
        self.rec = RecordingPyxrt(**kw)
        self.fake = self.rec.make_module()
        npu_pipeline.pyxrt = self.fake

    def test_xrt_multiple_devices_refused_before_registration(self):
        # XRT device 0 is ambiguous when XRT enumerates several
        # devices: refuse before any xclbin / hardware context
        self._install(xrt_devices=2)
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            self._pipeline("npu", root)
        self.assertEqual(ctx.exception.reason, "AMBIGUOUS")
        self.assertNotIn("xclbin", self.rec.calls)
        self.assertNotIn("register_xclbin", self.rec.calls)
        self.assertNotIn("hw_context", self.rec.calls)

    def test_xrt_bdf_mismatch_refused_before_registration(self):
        # the opened XRT device is a different PCI address than the
        # configured accelerator
        self._install(xrt_bdf="0000:c4:00.1")
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            self._pipeline("npu", root)
        self.assertEqual(ctx.exception.reason, "MISMATCHED")
        self.assertNotIn("xclbin", self.rec.calls)
        self.assertNotIn("hw_context", self.rec.calls)

    def test_xrt_unidentifiable_device_refused(self):
        self._install(xrt_bdf="")
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            self._pipeline("npu", root)
        self.assertEqual(ctx.exception.reason, "MISMATCHED")
        self.assertNotIn("xclbin", self.rec.calls)

    def test_sysfs_visible_but_node_missing_is_refused(self):
        # a container can see the host's sysfs without the device node
        # being passed through: PCI identity alone must not pass. Use
        # a path that is absent even on a host that has the device.
        import shutil
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        d = node()                       # a file named accel0
        shutil.rmtree(os.path.dirname(d))
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", d, root)   # now absent
        self.assertEqual(ctx.exception.reason, "MISSING")
        self.assertIn("does not exist", str(ctx.exception))

    def test_node_not_accessible_is_refused(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        p = node()
        os.chmod(p, 0o000)
        self.addCleanup(os.chmod, p, 0o666)
        if os.access(p, os.R_OK | os.W_OK):  # running as root
            self.skipTest("root bypasses permission bits")
        with self.assertRaises(hardware.HardwareRefused) as ctx:
            hardware.check_ready("npu", p, root)
        self.assertEqual(ctx.exception.reason, "MISSING")

    def test_sysfs_bdf_matches_xrt_format(self):
        root = sysfs({"accel0": hardware.TARGET_PCI["npu"]})
        self.assertEqual(hardware.sysfs_bdf(root, "/dev/accel/accel0"),
                         "0000:c3:00.1")
        self.assertEqual(hardware._norm_bdf("c3:00.1"), "0000:c3:00.1")


if __name__ == "__main__":
    unittest.main()
