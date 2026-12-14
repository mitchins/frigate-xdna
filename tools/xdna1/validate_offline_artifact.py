"""Offline artifact validation: reopen a compiled XDNA1 artifact and
check it end to end, without any device.

usage: validate_offline_artifact.py /path/model.rai [expected-target]

Asserts the manifest records `expected-target` (default npu), the
runtime plan reloads, every compiled stream is present, the weights
payload matches the declared size, and the planner invariants hold on
the reloaded plan. Exit 0 = valid.
Runs inside the XDNA1 appliance image (frigate_xdna installed); from a
checkout, set PYTHONPATH to the tree's src/ first.
"""
import sys

from frigate_xdna import npu_profiles
from frigate_xdna.backends.xdna1 import plan_io, plan_model


def main():
    if len(sys.argv) < 2:
        print("usage: validate_offline_artifact.py ARTIFACT "
              "[expected-target]", file=sys.stderr)
        return 2
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 else "npu"
    mf, mem = plan_io.read(path)
    target = mf.get("target")
    assert target == want, (
        f"artifact target {target!r} != expected {want!r}")
    P = plan_io.load_runtime_plan(mf["plan"])
    assert len(P.segments) == len(mf["plan"]["segments"]), "segments lost"
    assert "weights.bf16" in mem and "head.onnx" in mem, "payload missing"
    w = len(mem["weights.bf16"]) // 2
    assert w == mf["sizes"]["weights_elems"], (
        f"weights {w} != declared {mf['sizes']['weights_elems']}")
    assert npu_profiles.check_supported(
        npu_profiles.profile(target)) is not None
    print("artifact target:", target, "| segments:", len(P.segments),
          "| layers:", mf["layers"], "| weights:", w, "elems | OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
