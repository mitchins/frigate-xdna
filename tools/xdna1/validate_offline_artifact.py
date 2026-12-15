"""Offline artifact validation: reopen a compiled XDNA1/XDNA2 artifact
and check it end to end, without any device.

usage: validate_offline_artifact.py ARTIFACT [expected-target]

Every check reports an explicit, named error (exit 1) rather than
raising an assertion:

- the manifest records the expected target (default npu; npu2 needs to
  be asked for explicitly, so a mis-targeted artifact is never
  accepted silently)
- every instruction-stream member the plan expects is present
  (seg<a>_<b>.bin for every segment) and non-empty
- the packed weight byte count equals both the manifest's declared
  element count and the reloaded runtime plan's w_elems
- the runtime plan reloads and its profile is one the backend supports

Exit 0 = valid, 1 = invalid, 2 = usage error.
Runs inside the XDNA1 appliance image (frigate_xdna installed); from a
checkout, set PYTHONPATH to the tree's src/ first.
"""
import sys

from frigate_xdna import npu_profiles
from frigate_xdna.backends.xdna1 import plan_io


def fail(msg):
    print(f"INVALID: {msg}", file=sys.stderr)
    return 1


def main():
    if len(sys.argv) < 2:
        print("usage: validate_offline_artifact.py ARTIFACT "
              "[expected-target]", file=sys.stderr)
        return 2
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else "npu"
    try:
        mf, mem = plan_io.read(path)
    except Exception as e:
        return fail(f"artifact unreadable: {type(e).__name__}: {e}")
    target = mf.get("target")
    if target != want:
        return fail(
            f"artifact target {target!r} != expected {want!r}")
    try:
        P = plan_io.load_runtime_plan(mf["plan"])
    except Exception as e:
        return fail(f"runtime plan does not reload: {type(e).__name__}: {e}")
    try:
        npu_profiles.check_supported(npu_profiles.profile(target))
    except ValueError as e:
        return fail(f"target profile unsupported: {e}")
    missing = []
    for a, b in P.segments:
        name = f"seg{a}_{b}.bin"
        if name not in mem:
            missing.append(f"{name} (absent)")
        elif not mem[name]:
            missing.append(f"{name} (empty)")
    if missing:
        return fail("instruction streams: " + ", ".join(missing))
    if "weights.bf16" not in mem:
        return fail("weights.bf16 missing from artifact")
    w_bytes = len(mem["weights.bf16"])
    declared = int(mf["sizes"]["weights_elems"])
    if w_bytes != declared * 2:
        return fail(
            f"weights are {w_bytes} bytes but the manifest declares "
            f"{declared} elements ({declared * 2} bytes)")
    if getattr(P, "w_elems", declared) * 2 != w_bytes:
        return fail(
            f"weights are {w_bytes} bytes but the runtime plan needs "
            f"{P.w_elems} elements")
    if "head.onnx" not in mem:
        return fail("head.onnx missing from artifact")
    print(f"VALID target={target} segments={len(P.segments)} "
          f"layers={mf['layers']} weights={declared} elems "
          f"({w_bytes} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
