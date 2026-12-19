"""The loaded artifact's target must match the physical NPU (fake XRT, no device)."""
import os
import tempfile
import unittest
from unittest import mock

from frigate_xdna.backends.xdna1 import device_check, npu_pipeline

BDF = "0000:c5:00.1"


def _sysfs(vendor="0x1022", device="0x1502"):
    root = tempfile.mkdtemp()
    d = os.path.join(root, "bus", "pci", "devices", BDF)
    os.makedirs(d)
    for key, value in (("vendor", vendor), ("device", device)):
        if value is not None:
            with open(os.path.join(d, key), "w") as f:
                f.write(value + "\n")
    return root


def _xrt(count=1, bdf=BDF):
    xrt = mock.Mock()
    xrt.enumerate_devices.return_value = count
    xrt.device.return_value.get_info.return_value = bdf
    return xrt


class TestOpenDevice(unittest.TestCase):
    def _refused(self, said, xrt=None, target="npu", root=None):
        xrt = xrt or _xrt()
        root = root or _sysfs()
        with self.assertRaisesRegex(device_check.DeviceRefused, said):
            device_check.open_device(xrt, target, root)
        xrt.device.return_value.register_xclbin.assert_not_called()
        return xrt

    def test_an_xdna1_artifact_on_an_xdna1_npu(self):
        xrt = _xrt()
        dev = device_check.open_device(xrt, "npu", _sysfs())
        self.assertIs(dev, xrt.device.return_value)

    def test_a_target_that_does_not_run_never_touches_the_device(self):
        # even on the matching hardware, and when the artifact names no target
        for target in ("npu2", None, "npu9"):
            xrt = self._refused("cannot run", target=target,
                                root=_sysfs(device="0x17f0"))
            xrt.enumerate_devices.assert_not_called()
            xrt.device.assert_not_called()

    def test_mismatch_and_ambiguity_are_refused(self):
        self._refused("1022:17f0", root=_sysfs(device="0x17f0"))
        self._refused("unreadable", root=_sysfs(device=None))
        self._refused("unreadable", root=tempfile.mkdtemp())
        self._refused("0 devices", xrt=_xrt(count=0))
        self._refused("2 devices", xrt=_xrt(count=2))
        self._refused("unexpected PCI address", xrt=_xrt(bdf="../../x"))
        broken = _xrt()
        broken.device.return_value.get_info.side_effect = RuntimeError("no bdf")
        self._refused("cannot identify", xrt=broken)


class TestPipelineChecksBeforeRegistering(unittest.TestCase):
    def test_a_refused_device_gets_no_xclbin(self):
        xrt = _xrt(count=2)
        with mock.patch.dict("sys.modules", {"pyxrt": xrt}), \
                self.assertRaises(npu_pipeline.DeviceRefused):
            npu_pipeline.NpuPipeline(
                None, [], b"", "x.xclbin", {}, None, dfl_head={}, target="npu")
        xrt.xclbin.assert_not_called()
        xrt.device.return_value.register_xclbin.assert_not_called()


if __name__ == "__main__":
    unittest.main()
