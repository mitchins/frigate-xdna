"""Offline artifact validation: reopen a compiled XDNA1 artifact and
check it end to end, without any device.

usage: validate_offline_artifact.py /path/model.rai [expected-target]

Asserts the manifest records `expected-target` (default npu), the
runtime plan reloads, and plan_model.check() is empty. Exit 0 = valid.
Runs inside the XDNA1 appliance image (frigate_xdna installed); from a
checkout, set PYTHONPATH to the tree's src/ first.
"""
import sys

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
    errs = plan_model.check(P)
    assert not errs, errs
    print("artifact target:", target, "| segments:", len(P.segments),
          "| layers:", mf["layers"], "| check(): OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
