"""NPU head-tensor capture and ORT comparison (needs the device).

The CPU executor parity harness (ort_parity.py) proves the planner;
this proves the PHYSICAL NPU produced the same head tensors. The raw
head tensors are what the compiled plan computes on the device and the
ONNX detect head consumes, so they are compared tensor-for-tensor
against an ONNX Runtime CPU run of the full source model.

usage: npu_head_parity.py ARTIFACT MODEL.onnx OUT.npz
env:   FXDNA_XDNA1_TARGET  must equal the artifact's target (an npu2
       artifact therefore needs the explicit experimental opt-in
       FXDNA_XDNA1_TARGET=npu2, exactly as serving does)
       FXDNA_NPU_RTOL      relative bound, default 5e-2 (the device runs
                           bf16 against ORT's fp32: a bound, not bitwise)

A PASS requires all of the following; anything else is a FAIL:

- the artifact records a known target and it equals the opt-in
- every head the detect head declares is returned by the NPU, and no
  other (zero or missing heads can never pass)
- every NPU head and every ORT reference is finite
- every head within the relative bound
- the host passes ran through the PACKAGED libhostpass.so of the
  installed appliance (never a build from source), which is recorded

Output and OUT.npz record the complete SHA-256 of the artifact, the
source model, the xclbin / head / weights members inside the artifact
and the hostpass library, so the evidence identifies the exact bytes
that ran. The installed frigate_xdna package is used; nothing is put
on sys.path ahead of it.

Exit codes are kept unambiguous on purpose:

  0  PASS: every expected head was compared and is within bound
  1  FAIL: heads were compared and something is wrong (missing,
         non-finite, out of bound, undeclared), or the detect head
         declares nothing, or hostpass did not resolve to the packaged
         library
  2  environment/usage error, nothing compared (bad arguments, missing
         package, missing or unreadable artifact, opt-in not matching
         the artifact, or the hardware gate refusing: device absent,
         not passed through, mismatched or ambiguous)

A run that exits 2 has produced no parity result at all and must not
be recorded as one.
"""
import hashlib
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, shape_inference

try:
    from frigate_xdna.backends.xdna1 import (
        hardware,
        hostpass,
        npu_pipeline,
        plan_io,
    )
except ModuleNotFoundError as e:  # pragma: no cover
    # Never a parity FAIL and never a traceback: an environment error.
    # Nothing is prepended to sys.path here on purpose (see the module
    # docstring); from a checkout set PYTHONPATH to the tree's src/.
    print(
        f"environment error: {e}. Run inside the XDNA1 appliance image, "
        "or set PYTHONPATH to the checkout's src/ directory.",
        file=sys.stderr,
    )
    raise SystemExit(2) from e

SEED = 42


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: str) -> str:
    # resolve at the sink as well: the operator names these files and
    # this is the only place they are opened for hashing
    with open(os.path.realpath(path), "rb") as f:
        return sha256(f.read())


def packaged_hostpass() -> tuple[str, str]:
    """(path, sha256) of the library the worker would load, required to
    be the packaged one. Raises if resolution would fall back to a build
    from source or an explicit override: the parity run must exercise
    the appliance's reviewed bytes."""
    so = hostpass._resolve_so()
    if os.path.dirname(os.path.abspath(so)) != os.path.abspath(hostpass._here):
        raise RuntimeError(
            f"hostpass resolved to {so!r}, not the packaged library next "
            f"to the module ({hostpass._here}); refusing to run parity "
            "against a library that is not the appliance's")
    return so, file_sha256(so)


def _check_head(h, got, want, rtol):
    """One head. Returns (ok, relative_deviation, line); the deviation
    is 0.0 for any failure that has no meaningful number."""
    if got.shape != want.shape:
        return False, 0.0, f"head {h}: SHAPE {got.shape} != ORT {want.shape}"
    if not np.isfinite(want).all():
        return False, 0.0, f"head {h}: NONFINITE in the ORT reference"
    if not np.isfinite(got).all():
        return False, 0.0, f"head {h}: NONFINITE on the NPU"
    diff = float(np.max(np.abs(got - want)))
    scale = float(np.max(np.abs(want)))
    # an all-zero reference has no relative scale: fall back to the
    # absolute difference rather than dividing by ~0
    rel = diff / scale if scale > 0.0 else diff
    good = rel <= rtol
    return good, rel, (f"head {h[-28:]:28s} shape {str(want.shape):20s} "
                       f"max|diff| {diff:.3e} rel {rel:.3e} "
                       f"{'ok' if good else 'OVER'}")


def compare_heads(expected, npu_heads, ort_heads, rtol):
    """Compare every expected head. Returns (all_ok,
    worst_relative_deviation, lines).

    A head that is expected but missing from either side, non-finite
    on either side, or out of tolerance fails the run. An empty
    expected list is a failure too: an empty loop would otherwise fall
    through with the result untouched.
    """
    ok = True
    worst_rel = 0.0
    lines = []
    if not expected:
        return False, 0.0, ["no expected heads: nothing to compare"]
    for h in expected:
        if h not in npu_heads or h not in ort_heads:
            lines.append(f"head {h}: MISSING "
                         f"(npu={h in npu_heads}, ort={h in ort_heads})")
            ok = False
            continue
        good, rel, line = _check_head(
            h, np.asarray(npu_heads[h], dtype=np.float64),
            np.asarray(ort_heads[h], dtype=np.float64), rtol)
        ok = ok and good
        worst_rel = max(worst_rel, rel)
        lines.append(line)
    return ok, worst_rel, lines


def resolve_inputs(argv):
    """Arguments and environment, resolved once.

    Returns (dict, exit_code). A nonzero exit code is an environment
    or usage error: nothing has been compared, so it is never 1. Paths
    are resolved to absolute, normalized form here, at the entry
    point, before any file is opened.

    The opt-in must be stated and must equal the artifact's target
    before anything is loaded: from_artifact enforces it too, and it
    is kept in the record so the evidence shows which target was
    asked for.
    """
    if len(argv) != 3:
        print("usage: npu_head_parity.py ARTIFACT MODEL.onnx OUT.npz",
              file=sys.stderr)
        return None, 2
    artifact, model_path, out_npz = (os.path.realpath(a) for a in argv)
    opt_in = os.environ.get("FXDNA_XDNA1_TARGET")
    for path in (artifact, model_path):
        if not os.path.isfile(path):
            print(f"environment error: {path!r} is not a file",
                  file=sys.stderr)
            return None, 2
    try:
        manifest, members = plan_io.read(artifact)
    except Exception as e:
        print(f"environment error: artifact {artifact!r} is unreadable: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return None, 2
    target = manifest.get("target")
    if target not in hardware.TARGET_PCI:
        print(f"FAIL: artifact target {target!r} is not a known target")
        return None, 1
    if opt_in != target:
        print(f"environment error: FXDNA_XDNA1_TARGET={opt_in!r} but the "
              f"artifact targets {target!r}; set the opt-in to match "
              "(serving requires the same)", file=sys.stderr)
        return None, 2
    return {"artifact": artifact, "model_path": model_path,
            "out_npz": out_npz, "opt_in": opt_in, "target": target,
            "manifest": manifest, "members": members,
            "rtol": float(os.environ.get("FXDNA_NPU_RTOL", "5e-2"))}, 0


def source_input(model_path):
    """(input_name, size) of the full source model: the single graph
    input that is not an initializer, and its spatial size."""
    model = shape_inference.infer_shapes(onnx.load(model_path))
    inits = {t.name for t in model.graph.initializer}
    in_name = next(i.name for i in model.graph.input if i.name not in inits)
    size = int(model.graph.input[0].type.tensor_type.shape.dim[2].dim_value)
    return in_name, size


def ort_reference(model_path, in_name, expected, x_chw):
    """ONNX Runtime (CPU) run of the full source model on x_chw with
    every expected head exposed as a graph output."""
    model = shape_inference.infer_shapes(onnx.load(model_path))
    m2 = onnx.ModelProto()
    m2.CopyFrom(model)
    have = {o.name for o in m2.graph.output}
    for h in expected:
        if h not in have:
            m2.graph.output.append(helper.make_empty_tensor_value_info(h))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(m2.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    return dict(zip(expected, sess.run(expected, {in_name: x_chw})))


def write_evidence(path, record, x_chw, names, npu_heads, ort_heads):
    np.savez(path, input=x_chw, names=np.array(names),
             record=np.array(repr(record)),
             **{f"npu_{h}": npu_heads[h] for h in names if h in npu_heads},
             **{f"ort_{h}": ort_heads[h] for h in names if h in ort_heads})
    print("evidence:", path)


def main():
    inputs, code = resolve_inputs(sys.argv[1:])
    if inputs is None:
        return code
    try:
        so_path, so_sha = packaged_hostpass()
    except Exception as e:
        print(f"FAIL: {e}")
        return 1

    artifact, model_path = inputs["artifact"], inputs["model_path"]
    opt_in, target, rtol = inputs["opt_in"], inputs["target"], inputs["rtol"]
    try:
        pipe, _ = npu_pipeline.NpuPipeline.from_artifact(artifact)
    except hardware.HardwareRefused as e:
        # the gate refused before any xclbin registration or hardware
        # context: nothing was compared, so this is not a parity FAIL
        print(f"environment error: hardware gate refused [{e.reason}]: {e}",
              file=sys.stderr)
        return 2
    expected = sorted(h.name for h in pipe.head.get_inputs())
    if not expected:
        print("FAIL: the detect head declares no inputs; nothing to compare")
        return 1

    in_name, size = source_input(model_path)
    x_chw = np.random.default_rng(SEED).uniform(
        0.0, 1.0, (1, 3, size, size)).astype(np.float32)
    npu_heads = pipe.head_inputs_native(x_chw)
    extra = sorted(set(npu_heads) - set(expected))
    ort_heads = ort_reference(model_path, in_name, expected, x_chw)

    ok, worst_rel, lines = compare_heads(expected, npu_heads, ort_heads,
                                         rtol)
    if extra:
        print(f"FAIL: NPU returned heads the detect head does not "
              f"declare: {extra}")
        ok = False

    members = inputs["members"]
    record = {
        "target": target,
        "opt_in": opt_in,
        "device_pci": pipe.hw_pci,
        "device_bdf": pipe.hw_bdf,
        "artifact_sha256": file_sha256(artifact),
        "source_onnx_sha256": file_sha256(model_path),
        "manifest_source_sha256": inputs["manifest"].get("source_sha256"),
        "xclbin_sha256": sha256(members["model.xclbin"]),
        "head_onnx_sha256": sha256(members["head.onnx"]),
        "weights_sha256": sha256(members["weights.bf16"]),
        "hostpass_path": so_path,
        "hostpass_sha256": so_sha,
        "frigate_xdna": os.path.dirname(
            os.path.dirname(os.path.abspath(npu_pipeline.__file__))),
        "rtol": rtol,
        "seed": SEED,
        "heads_compared": len(expected),
        "worst_relative_deviation": worst_rel,
        "result": "PASS" if ok else "FAIL",
    }
    print(f"device {record['device_pci']} @ {record['device_bdf']} | "
          f"target {target} (opt-in {opt_in}) | plan input {in_name} "
          f"{size}x{size}")
    for line in lines:
        print(line)
    for k in ("artifact_sha256", "source_onnx_sha256", "xclbin_sha256",
              "head_onnx_sha256", "weights_sha256", "hostpass_path",
              "hostpass_sha256", "frigate_xdna"):
        print(f"{k}: {record[k]}")
    print(f"heads compared {len(expected)} | worst relative deviation "
          f"{worst_rel:.3e} vs {rtol:.1e} -> {record['result']}")
    write_evidence(inputs["out_npz"], record, x_chw,
                   sorted(set(expected) | set(npu_heads)), npu_heads,
                   ort_heads)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
