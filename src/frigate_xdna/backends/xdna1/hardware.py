"""Runtime hardware gate for the XDNA1 backend (OPEN-02).

Offline compilation target selection (`compiler.xdna1.detect_target`)
never proves what hardware will serve the artifact. Before any XRT
device is opened, an xclbin registered or a hardware context created,
the configured accelerator device, the selected XRT device and the
artifact target must agree:

    npu  (XDNA1) -> PCI 1022:1502
    npu2 (XDNA2) -> PCI 1022:17f0

Everything fails closed: a missing, unidentifiable, ambiguous,
unsupported or mismatched device is a refusal, never a default. There
is no device-free runtime — absence of hardware is a refusal.

XRT device selection is provably correct, never silent: the gate
requires exactly one accel device on the system and that it matches
the artifact target's PCI id, so `pyxrt.device(0)` can only have
opened that device. Several accel devices (or a configured device
that is not the one present) are refused instead of resolved to
index 0.
"""
from __future__ import annotations

import os

from ... import npu_profiles

# single source of truth for the generation -> PCI mapping
TARGET_PCI = {dev: p.pci_id
              for dev, p in npu_profiles.PROFILES.items() if p.pci_id}
ACCEL_CLASS = "class/accel"


class HardwareRefused(RuntimeError):
    """The physical device does not satisfy the artifact target.

    .reason is a stable code: MISSING, UNIDENTIFIABLE, AMBIGUOUS,
    UNSUPPORTED or MISMATCHED.
    """

    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _accel_pci(sys_root: str, name: str) -> str | None:
    dev = os.path.join(sys_root, ACCEL_CLASS, name, "device")
    try:
        with open(os.path.join(dev, "vendor"), encoding="utf-8") as f:
            vendor = f.read().strip()
        with open(os.path.join(dev, "device"), encoding="utf-8") as f:
            device = f.read().strip()
    except OSError:
        return None
    if not vendor or not device:
        return None
    return f"{vendor}:{device}".replace("0x", "")


def accel_devices(sys_root: str = "/sys") -> list[tuple[str, str | None]]:
    """(name, pci-or-None) for every accel device; None = unidentifiable."""
    base = os.path.join(sys_root, ACCEL_CLASS)
    try:
        names = sorted(os.listdir(base))
    except OSError:
        return []
    out = []
    for name in names:
        if os.path.isdir(os.path.join(base, name, "device")):
            out.append((name, _accel_pci(sys_root, name)))
    return out


def check_ready(target: str, configured_device: str,
                sys_root: str = "/sys") -> str:
    """Verify the physical device can serve `target`; return its PCI id.

    `configured_device` is the configured accelerator path (e.g.
    /dev/accel/accel0). Raises HardwareRefused with a stable .reason:

    MISSING        no accelerator device node / sysfs entry
    UNIDENTIFIABLE the device exists but its PCI id is unreadable
    AMBIGUOUS      more than one accelerator device (which one would
                   XRT device 0 be? never guessed)
    UNSUPPORTED    a PCI id this backend has no target for
    MISMATCHED     a supported device of the wrong generation
    """
    expected = TARGET_PCI.get(target)
    if expected is None:
        raise HardwareRefused(
            "UNSUPPORTED", f"unknown artifact target {target!r}")
    devices = accel_devices(sys_root)
    if not devices:
        raise HardwareRefused(
            "MISSING",
            "no accelerator device found; the XDNA1 runtime needs "
            "physical hardware (offline compilation does not)")
    if len(devices) > 1:
        raise HardwareRefused(
            "AMBIGUOUS",
            f"{len(devices)} accelerator devices present "
            f"({', '.join(n for n, _ in devices)}); this backend serves "
            "exactly one NPU and will not guess which one XRT device 0 "
            "opens")
    name, pci = devices[0]
    want_name = os.path.basename((configured_device or "").strip()
                                 or "/dev/accel/accel0")
    if name != want_name:
        raise HardwareRefused(
            "MISMATCHED",
            f"configured accelerator {configured_device!r} is not the "
            f"present device ({name})")
    if pci is None:
        raise HardwareRefused(
            "UNIDENTIFIABLE",
            f"accelerator {name}: PCI vendor/device unreadable")
    if pci not in TARGET_PCI.values():
        raise HardwareRefused(
            "UNSUPPORTED",
            f"accelerator {name} is {pci}: no XDNA target for it")
    if pci != expected:
        raise HardwareRefused(
            "MISMATCHED",
            f"accelerator {name} is {pci} but the artifact targets "
            f"{target} ({expected})")
    return pci
