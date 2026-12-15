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

Preconditions, all checked before any hardware is touched (the device
is opened only after these pass):

- the artifact records a known target and it equals the opt-in
- the source ONNX file's SHA-256 equals the artifact manifest's
  `source_sha256` (the artifact was compiled from exactly this model)
- the source model has a single graph input of concrete float32 shape
  [1, 3, H, W] with H == W, and H equals the artifact plan's
  `input_size`
- the artifact's detect head declares at least one input
- the host passes ran through the PACKAGED libhostpass.so of the
  installed appliance (never a build from source), which is recorded

A PASS requires all of the following; anything else is a FAIL:

- every head the detect head declares is returned by the NPU, and no
  other (zero or missing heads can never pass)
- every NPU head and every ORT reference is finite
- every head within the relative bound

Output and OUT.npz record the complete SHA-256 of the artifact, the
source model, the xclbin / head / weights members inside the artifact
and the hostpass library, so the evidence identifies the exact bytes
that ran. The installed frigate_xdna package is used; nothing is put
on sys.path ahead of it.

Exit codes are kept unambiguous on purpose:

  0  PASS: every expected head was compared and is within bound
  1  FAIL: the comparison ran and did not pass — a head missing,
         non-finite, out of bound or undeclared, the NPU inference
         raising, the detect head declaring nothing, or hostpass not
         resolving to the packaged library
  2  environment/usage error, nothing compared: bad arguments, missing
         package, missing or unreadable artifact or model, the source
         model not matching the artifact manifest, an invalid or
         mismatched source input shape, the opt-in not matching the
         artifact, the hardware gate refusing (device absent, not
         passed through, mismatched or ambiguous), the ORT reference
         failing, or the evidence file not being writable

A run that exits 2 has produced no parity result at all and must not
be recorded as one.
"""
import hashlib
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, shape_inference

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


class EnvError(Exception):
    """Could not attempt the comparison: nothing was compared."""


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


def artifact_heads(members) -> list[str]:
    """Head tensors the artifact's detect head declares as inputs
    (members['head.onnx'], the CPU head session). Read from the model
    itself, so this needs no device."""
    try:
        head = onnx.load_from_string(members["head.onnx"])
    except Exception as e:
        raise EnvError(f"artifact head.onnx is unreadable: "
                       f"{type(e).__name__}: {e}") from e
    inits = {t.name for t in head.graph.initializer}
    return sorted(i.name for i in head.graph.input if i.name not in inits)


def source_model(model_path):
    """The loaded source model with shapes inferred."""
    try:
        return shape_inference.infer_shapes(onnx.load(model_path))
    except Exception as e:
        raise EnvError(f"source model {model_path!r} is unreadable: "
                       f"{type(e).__name__}: {e}") from e


def source_input(model, artifact_size: int) -> tuple[str, int]:
    """Validate the source model's input and return (name, size).

    There must be exactly one graph input that is not an initializer,
    of concrete float32 shape [1, 3, H, W] with H == W, and H must equal
    the artifact plan's input_size: the tensor fed to the NPU is built
    from this shape, so an unexpected or mismatched input is refused
    rather than silently producing a shape error on the device.
    """
    inits = {t.name for t in model.graph.initializer}
    inputs = [i for i in model.graph.input if i.name not in inits]
    if len(inputs) != 1:
        raise EnvError(
            f"source model must have exactly one graph input (not an "
            f"initializer); found {len(inputs)}")
    inp = inputs[0]
    tt = inp.type.tensor_type
    dims = [d for d in tt.shape.dim]
    if len(dims) != 4:
        raise EnvError(
            f"source input {inp.name!r} must be rank 4 [1, 3, H, W]; "
            f"got rank {len(dims)}")
    if not all(d.HasField("dim_value") and d.dim_value > 0 for d in dims):
        raise EnvError(
            f"source input {inp.name!r} must have concrete positive "
            f"dimensions; got symbolic or non-positive dims")
    shape = [int(d.dim_value) for d in dims]
    if tt.elem_type != TensorProto.FLOAT:
        raise EnvError(
            f"source input {inp.name!r} must be float32; got "
            f"elem_type {tt.elem_type}")
    if shape[0] != 1 or shape[1] != 3 or shape[2] != shape[3]:
        raise EnvError(
            f"source input {inp.name!r} must be [1, 3, H, H]; got {shape}")
    size = shape[2]
    if size != artifact_size:
        raise EnvError(
            f"source input {inp.name!r} is {size}x{size} but the artifact "
            f"plan expects {artifact_size}x{artifact_size}")
    return inp.name, size


def resolve_inputs(argv):
    """Arguments, environment and offline preconditions, resolved once.

    Returns (dict, exit_code). Anything that prevents the comparison
    from being attempted is an environment error (2): nothing compared.

    The opt-in must be stated and must equal the artifact's target, and
    the source model's SHA-256 must equal the artifact manifest's
    `source_sha256`: both are enforced here, before any hardware is
    touched, and kept in the record so the evidence shows what was
    asked for and against which bytes.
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
        print(f"environment error: artifact target {target!r} is not a "
              "known target", file=sys.stderr)
        return None, 2
    if opt_in != target:
        print(f"environment error: FXDNA_XDNA1_TARGET={opt_in!r} but the "
              f"artifact targets {target!r}; set the opt-in to match "
              "(serving requires the same)", file=sys.stderr)
        return None, 2
    source_sha = file_sha256(model_path)
    want_sha = manifest.get("source_sha256")
    if not want_sha:
        print("environment error: the artifact manifest records no "
              "source_sha256; recompile it with this backend",
              file=sys.stderr)
        return None, 2
    if source_sha != want_sha:
        print(f"environment error: source model SHA-256 {source_sha} does "
              f"not equal the artifact manifest's source_sha256 "
              f"{want_sha}; this is not the model the artifact was "
              "compiled from", file=sys.stderr)
        return None, 2
    try:
        plan_size = int(manifest["plan"]["input_size"])
        model = source_model(model_path)
        in_name, size = source_input(model, plan_size)
        expected = artifact_heads(members)
    except EnvError as e:
        print(f"environment error: {e}", file=sys.stderr)
        return None, 2
    except (KeyError, TypeError, ValueError) as e:
        print(f"environment error: artifact manifest is incomplete: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return None, 2
    if not expected:
        print("FAIL: the detect head declares no inputs; nothing to compare")
        return None, 1
    try:
        rtol = float(os.environ.get("FXDNA_NPU_RTOL", "5e-2"))
    except ValueError as e:
        print(f"environment error: FXDNA_NPU_RTOL is not a number: {e}",
              file=sys.stderr)
        return None, 2
    return {"artifact": artifact, "model_path": model_path,
            "out_npz": out_npz, "opt_in": opt_in, "target": target,
            "manifest": manifest, "members": members,
            "source_sha256": source_sha, "model": model,
            "in_name": in_name, "size": size, "expected": expected,
            "rtol": rtol}, 0


def ort_reference(model, in_name, expected, x_chw):
    """ONNX Runtime (CPU) run of the full source model on x_chw with
    every expected head exposed as a graph output. Any failure here
    means no reference could be produced: EnvError, nothing compared."""
    m2 = onnx.ModelProto()
    m2.CopyFrom(model)
    have = {o.name for o in m2.graph.output}
    for h in expected:
        if h not in have:
            m2.graph.output.append(helper.make_empty_tensor_value_info(h))
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(m2.SerializeToString(), so,
                                    providers=["CPUExecutionProvider"])
        return dict(zip(expected, sess.run(expected, {in_name: x_chw})))
    except Exception as e:
        raise EnvError(f"the ORT reference could not be produced: "
                       f"{type(e).__name__}: {e}") from e


def write_evidence(path, record, x_chw, names, npu_heads, ort_heads):
    try:
        np.savez(path, input=x_chw, names=np.array(names),
                 record=np.array(repr(record)),
                 **{f"npu_{h}": npu_heads[h] for h in names
                    if h in npu_heads},
                 **{f"ort_{h}": ort_heads[h] for h in names
                    if h in ort_heads})
    except Exception as e:
        raise EnvError(f"evidence file {path!r} could not be written: "
                       f"{type(e).__name__}: {e}") from e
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

    artifact = inputs["artifact"]
    opt_in, target, rtol = inputs["opt_in"], inputs["target"], inputs["rtol"]
    expected = inputs["expected"]
    in_name, size = inputs["in_name"], inputs["size"]

    # everything up to here is offline; build the input and the ORT
    # reference before the device is opened so an ORT failure never
    # reaches the hardware
    x_chw = np.random.default_rng(SEED).uniform(
        0.0, 1.0, (1, 3, size, size)).astype(np.float32)
    try:
        ort_heads = ort_reference(inputs["model"], in_name, expected, x_chw)
    except EnvError as e:
        print(f"environment error: {e}", file=sys.stderr)
        return 2

    try:
        pipe, _ = npu_pipeline.NpuPipeline.from_artifact(artifact)
    except hardware.HardwareRefused as e:
        # the gate refused before any xclbin registration or hardware
        # context: nothing was compared, so this is not a parity FAIL
        print(f"environment error: hardware gate refused [{e.reason}]: {e}",
              file=sys.stderr)
        return 2
    except Exception as e:
        print(f"environment error: the artifact could not be activated: "
              f"{type(e).__name__}: {e}", file=sys.stderr)
        return 2
    live = sorted(h.name for h in pipe.head.get_inputs())
    if live != expected:
        print(f"FAIL: the live head session declares {live}, the artifact "
              f"head declares {expected}")
        return 1
    try:
        npu_heads = pipe.head_inputs_native(x_chw)
    except Exception as e:
        print(f"FAIL: NPU inference raised {type(e).__name__}: {e}")
        return 1
    extra = sorted(set(npu_heads) - set(expected))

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
        "source_onnx_sha256": inputs["source_sha256"],
        "manifest_source_sha256": inputs["manifest"].get("source_sha256"),
        "xclbin_sha256": sha256(members["model.xclbin"]),
        "head_onnx_sha256": sha256(members["head.onnx"]),
        "weights_sha256": sha256(members["weights.bf16"]),
        "hostpass_path": so_path,
        "hostpass_sha256": so_sha,
        "frigate_xdna": os.path.dirname(
            os.path.dirname(os.path.abspath(npu_pipeline.__file__))),
        "input_name": in_name,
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
    try:
        write_evidence(inputs["out_npz"], record, x_chw,
                       sorted(set(expected) | set(npu_heads)), npu_heads,
                       ort_heads)
    except EnvError as e:
        print(f"environment error: {e}", file=sys.stderr)
        return 2
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
