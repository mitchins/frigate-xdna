"""Real-model planner-executor parity against ONNX Runtime (CPU).

Builds the plan for MODEL, runs the fp32 plan executor and onnxruntime
on the same input, and compares every DFL head tensor. Head tensors are
exposed to ORT by appending them to the graph outputs; the input is a
fixed seeded uniform image, so runs are reproducible.

Tolerance: fp32 accumulation makes the worst head deviation
model-dependent (observed: C320 ~2.8e-05, T320 ~1.6e-04 — the latter
bit-identical between the equal-form and sized-form planning, i.e.
inherent executor accuracy rather than a planning defect). The default
threshold is therefore indicative; tighten with FXDNA_ORT_TOL when
comparing planner variants — form-to-form equality is pinned by
tests/unit/test_xdna1_plan_model.py instead.

Usage:  MODEL=/path/to/model.onnx python3 tools/xdna1/ort_parity.py
Env:    MODEL (required), FXDNA_ORT_TOL (default 2e-4)
Exit:   0 parity within tolerance, 1 otherwise
"""
import os
import sys

import numpy as np
import onnx
from onnx import helper, shape_inference

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
)
import onnxruntime as ort  # noqa: E402

from frigate_xdna.backends.xdna1 import plan_exec, plan_model  # noqa: E402


def main():
    model_path = os.environ.get("MODEL")
    if not model_path:
        print("MODEL=<onnx path> required", file=sys.stderr)
        return 2
    tol = float(os.environ.get("FXDNA_ORT_TOL", "2e-4"))

    model = shape_inference.infer_shapes(onnx.load(model_path))
    P = plan_model.build(model)
    rng = np.random.default_rng(42)
    x_chw = rng.uniform(0.0, 1.0, (1, 3, P.input_size, P.input_size)
                        ).astype(np.float32)
    ex = plan_exec.Exec(P, model, fp32=True)
    ex.run(np.ascontiguousarray(x_chw[0].transpose(1, 2, 0)))

    m2 = onnx.ModelProto()
    m2.CopyFrom(model)
    have = {o.name for o in m2.graph.output}
    for h in P.head_tensors:
        if h not in have:
            m2.graph.output.append(helper.make_empty_tensor_value_info(h))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(m2.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    x_name = P.input_name
    names = [o.name for o in sess.get_outputs()]
    refs = dict(zip(names, sess.run(names, {x_name: x_chw})))

    worst = 0.0
    for h in P.head_tensors:
        got = ex.get(h).transpose(2, 0, 1)[None]
        d = float(np.max(np.abs(got.astype(np.float64)
                                - refs[h].astype(np.float64))))
        if not np.isfinite(d):
            print(f"head {h[-28:]:28s} NONFINITE difference -> FAIL")
            return 1
        worst = max(worst, d)
        print(f"head {h[-28:]:28s} shape {str(refs[h].shape):20s} "
              f"max|diff| {d:.3e}")
    ok = worst <= tol
    print(f"worst {worst:.3e} vs tolerance {tol:.1e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
