"""Is the NPU that XRT opens the one an artifact was built for?

Checked before the xclbin is registered. Anything missing, unreadable or ambiguous
refuses: a design built for another NPU generation must never reach the device.
"""

import re

from ...npu_profiles import PROFILES
from ...observability.host_info import pci_id_at

_BDF = re.compile(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]")


class DeviceRefused(RuntimeError):
    """The artifact must not be loaded on this machine. Nothing ran on the NPU."""


def open_device(pyxrt, target, sys_root: str = "/sys"):
    """The XRT device to load an artifact built for `target` on, or DeviceRefused."""
    profile = PROFILES.get(target)
    if profile is None or not profile.runtime_enabled:
        raise DeviceRefused(f"artifact target {target!r} cannot run")
    try:
        count = pyxrt.enumerate_devices()
        if count != 1:
            raise DeviceRefused(f"XRT lists {count} devices, need exactly one")
        dev = pyxrt.device(0)
        bdf = str(dev.get_info(pyxrt.xrt_info_device.bdf))
    except DeviceRefused:
        raise
    except Exception as e:  # noqa: BLE001 - an unidentified device is refused
        raise DeviceRefused(f"cannot identify the NPU: {type(e).__name__}: {e}") from e
    if not _BDF.fullmatch(bdf):
        raise DeviceRefused(f"XRT reports an unexpected PCI address {bdf!r}")
    found = pci_id_at(sys_root, bdf)
    if found not in profile.pci_ids:
        raise DeviceRefused(
            f"NPU {bdf} is {found or 'unreadable'}, the artifact is built for "
            f"{target} ({', '.join(profile.pci_ids)})"
        )
    return dev
