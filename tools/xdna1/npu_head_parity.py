"""NPU head-tensor capture and ORT comparison (needs the device).

The CPU executor parity harness (ort_parity.py) proves the planner;
this proves the PHYSICAL NPU produced the same head tensors. The raw
head tensors are what the compiled plan computes on the device and the
ONNX detect head consumes, so they are compared tensor-for-tensor
against an ONNX Runtime CPU run of the full source model.

usage: npu_head_parity.py ARTIFACT MODEL.onnx [OUT.npz]
env:   FXDNA_NPU_RTOL (default 5e-2; the device runs bf16 against ORT's
       fp32, so the bound is relative, not bitwise)

1. ARTIFACT loads through the production worker path
   (NpuPipeline.from_artifact: both hardware gates).
2. One seeded input runs through the compiled plan on the NPU; the raw
   head tensors are captured (pipe.head_inputs_native).
3. ONNX Runtime (CPU) runs the full MODEL.onnx on the same input with
   every head tensor exposed as a graph output.
4. Per-head max|diff| and max relative deviation are printed; input,
   NPU heads and ORT heads are saved to OUT.npz for durable evidence.

Exit 0 = every head finite and within tolerance, 1 otherwise, 2 usage.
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

from frigate_xdna.backends.xdna1 import npu_pipeline  # noqa: E402


def compare_heads(npu_heads, ort_heads, rtol):
    """Per-head comparison. Returns (all_ok, worst_relative_deviation);
    prints one line per head."""
    ok = True
    worst_rel = 0.0
    for h in sorted(npu_heads):
        got = np.asarray(npu_heads[h], dtype=np.float64)
        want = np.asarray(ort_heads[h], dtype=np.float64)
        if got.shape != want.shape:
            print(f"head {h}: SHAPE {got.shape} != ORT {want.shape}")
            ok = False
            continue
        if not np.isfinite(got).all():
            print(f"head {h}: NONFINITE on the NPU")
            ok = False
            continue
        diff = float(np.max(np.abs(got - want)))
        rel = diff / (float(np.max(np.abs(want))) + 1e-9)
        worst_rel = max(worst_rel, rel)
        good = rel <= rtol
        ok = ok and good
        print(f"head {h[-28:]:28s} shape {str(want.shape):20s} "
              f"max|diff| {diff:.3e} rel {rel:.3e} "
              f"{'ok' if good else 'OVER'}")
    return ok, worst_rel


def main():
    if len(sys.argv) < 3:
        print("usage: npu_head_parity.py ARTIFACT MODEL.onnx [OUT.npz]",
              file=sys.stderr)
        return 2
    artifact, model_path = sys.argv[1], sys.argv[2]
    out_npz = sys.argv[3] if len(sys.argv) > 3 else None
    rtol = float(os.environ.get("FXDNA_NPU_RTOL", "5e-2"))

    model = shape_inference.infer_shapes(onnx.load(model_path))
    in_name = next(i.name for i in model.graph.input
                   if i.name not in {t.name for t in model.graph.initializer})
    size = int(model.graph.input[0].type.tensor_type.shape.dim[2].dim_value)

    pipe, mf = npu_pipeline.NpuPipeline.from_artifact(artifact)
    print(f"device: {pipe.hw_pci} @ {pipe.hw_bdf} | artifact target: "
          f"{mf.get('target')} | plan input: {in_name} {size}x{size}")
    rng = np.random.default_rng(42)
    x_chw = rng.uniform(0.0, 1.0, (1, 3, size, size)).astype(np.float32)
    npu_heads = pipe.head_inputs_native(x_chw)
    names = sorted(npu_heads)

    m2 = onnx.ModelProto()
    m2.CopyFrom(model)
    have = {o.name for o in m2.graph.output}
    for h in names:
        if h not in have:
            m2.graph.output.append(helper.make_empty_tensor_value_info(h))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(m2.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    ort_heads = dict(zip(names, sess.run(names, {in_name: x_chw})))

    ok, worst_rel = compare_heads(npu_heads, ort_heads, rtol)
    print(f"worst relative deviation {worst_rel:.3e} vs {rtol:.1e} -> "
          f"{'PASS' if ok else 'FAIL'}")
    if out_npz:
        np.savez(out_npz, input=x_chw, names=np.array(names),
                 **{f"npu_{h}": npu_heads[h] for h in names},
                 **{f"ort_{h}": ort_heads[h] for h in names})
        print("evidence:", out_npz)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
