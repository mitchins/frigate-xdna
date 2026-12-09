# YOLOv9 320 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-08)

Scope: **two models** (dbro's fine-tuned YOLOv9-S and YOLOv9-T, 320, 18 classes) on
**one XDNA1 host**, through the XDNA1 backend (`xdna1-bf16-v1`, `FXDNA_BACKEND=xdna1`).
YOLOv9 M/C/E and 640x640 support is verified in the planner + CPU executor on synthetic
graphs only; no stock Frigate, no 24 h soak. This is the XDNA1 counterpart of
[YOLOV9-320-SCALING.md](YOLOV9-320-SCALING.md) and uses its protocol so the numbers
can be read side by side; where it differs, the difference is listed.

Method: fresh data directory (cold compile) → `fxdna serve` → `prepare --wait`
(inspect, plan, 8 NPU instruction-stream builds, pack) → `activate --wait` →
ZMQ handshake with the stock Frigate wire contract → known-crop inference
(person check) → fixed-tensor sequential benchmark (N=300 + 20 warmup, one
1x3x320x320 float32 tensor). p50/p95/p99 are client-observed per-request
latencies; sustained req/s is N/total, measured. Driver: `tools/xdna1/e2e_bench.sh`
(`bench_sidecar.py`), run inside the development container
(`packaging/xdna1`), Ubuntu 26.04 XRT userspace. No peak FPS is derived by
reciprocating latency.

Differences from the XDNA2 report: the client is a protocol stand-in
(`tools/xdna1/frigate_client.py` / `bench_sidecar.py`), **not stock Frigate**
(so no "Frigate events" or "Frigate-reported ms" column); the model is the
18-class dbro export, not the 80-class WongKinYiu export (same YOLOv9-S
architecture and compute; only the final 1x1 head convolutions differ in
channel count, and both pad to one 128-wide NPU tile).

## Results (paired with the XDNA2 report)

Same columns as [YOLOV9-320-SCALING.md](YOLOV9-320-SCALING.md); XDNA2 values in
brackets. XDNA1 weights are dbro's 18-class export, not the 80-class
WongKinYiu export, so rows are not like-for-like.

| Var | Compile s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Person top | Frigate events | Result |
|---|---|---|---|---|---|---|---|
| T | 8.9 [434.0] | 6.4 [7.2] | 25.54 / 27.78 / 29.49 [7.37] | 38.0 [134.0] | 0.554 | not run | measured |
| S | 9.6-10.0 [547.4] | 15.7 [17.1] | 36.89 / 39.39 / 42.45 [8.98] | 26.2-26.6 [110.3] | 0.914 | not run | measured |
| M | - | - | - | - | - | - | **not run on hardware** (planner + CPU executor, synthetic only) |
| C | - | - | - | - | - | - | **not run on hardware** |
| E | - | - | - | - | - | - | **not run on hardware** |
| 640 (all) | - | - | - | - | - | - | **not run on hardware** |

Frigate: stock 0.18.3 ran S-320 as a third detector for ~6 min (2149/2149
completed); no 0.18.0 replay (walk2) and no T/M/C/E Frigate runs.

## Host and runtime

```text
CPU/APU:     Ryzen 9 7940HS (Phoenix)
NPU:         1022:1502 rev 0x00, subsystem 1f4c:b002, XDNA1 (AIE2, 4 usable columns)
board/BIOS:  "Venus series" F7BSC, AMI 1.09 (2023-11-20)
kernel:      7.0.14-30-pve (in-kernel amdxdna, srcversion 164AA59DE545F6F8216470A)
NPU FW:      1.5.5.391
power:       control=auto, autosuspend_delay_ms=5000

Runtime R-002 (inside the dev container; nothing installed on the host)
  XRT / shim:  2.21.75 (Ubuntu 26.04 packages libxrt-npu2, python3-xrt)
  toolchain:   mlir-aie 1.4.6.dev116+g0b57a9b, llvm-aie 22.0.0.2026120415+f09f544d
  python:      3.14.4; onnxruntime 1.32.0, numpy 2.5.5, pyzmq 27.3.0
  recipe:      xdna1-bf16-v1 (bf16 weights/activations, fp32 accumulation)
```

## Models

- `yolov9-s-v22-best_320.onnx`, SHA-256
  `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`, 20.8 MB,
  input `images [1,3,320,320]` float32, output `[1,22,2100]` (4 box + 18 classes),
  497 nodes (140 Conv, SiLU as Sigmoid+Mul, Add, Concat, Slice, Split, AvgPool,
  MaxPool, Resize).
- `yolov9-t-v22-best_320.onnx`, SHA-256
  `31bb840430708cf0a9497fde6b1799e42923858fa4e969a94bf00d88c47d2366`, 5.6 MB,
  input `images [1,3,320,320]` float32, output `[1,22,2100]`, 497 nodes (140 Conv).

Both from [dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9).

## Results

### Current (after host DFL/IPC + AIE2 epilogue + `4x1` `m=64` optimizations)

| Model | Cold prepare | Peak RSS (compile tree) | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | Sidecar CPU (core-ms/req) | Person top | Errors |
|---|---|---|---|---|---|---|---|---|
| YOLOv9-S 320 (run 1) | 9.6 s | 2040 MiB (28 procs) | 15.7 | 36.89 / 39.39 / 42.45 | 26.6 | 4.6 | 0.914 | none |
| YOLOv9-S 320 (run 2) | 10.0 s | 1869 MiB (27 procs) | 15.7 | 37.25 / 40.46 / 42.93 | 26.2 | 4.9 | 0.914 | none |
| YOLOv9-T 320 | 8.9 s | 2183 MiB (45 procs) | 6.4 | 25.54 / 27.78 / 29.49 | 38.0 | 4.1 | 0.554 | none |

Before the host-pass/epilogue optimizations S-320 was 40.6-42.0 ms p50
(23.5-24.3 req/s, 7.3-8.2 core-ms/req, 25.0 MB `.rai`); five cold runs, all
person checks 0.914 (ONNX Runtime fp32: 0.913).

* XDNA1 is ~4.1x slower than Strix Halo XDNA2 on S-320 (8.98 ms, 110.3 req/s);
  different hardware and software stack, not decomposed further.
* Cold prepare ~9-10 s (XDNA2: 7-16 min); compile is CPU-only.
* Max single request 157-184 ms: always the first after the idle window.

### Accuracy against ONNX Runtime fp32

On 50 held-out frames via `tools/xdna1/eval_native_hw.py`:
* **YOLOv9-S 320:** **46/46 reference detections (score >= 0.6) matched, IoU mean 0.997 /
  min 0.989 / p10 0.995, |score delta| mean 0.003 / max 0.011.** Native host path vs
  numpy executor: 16/16 frames bit-identical; native C `hp_decode_dfl_heads` vs
  `decode_yolo_raw`: 16/16 match. Over two ZMQ connections (`e2e_sidecar.sh`): 40/40 and
  12/12 matched; counters accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0.
* **YOLOv9-T 320:** **28/28 reference detections matched, IoU mean 0.996 / min 0.986 / p10
  0.994, |score delta| mean 0.005 / max 0.017.** Native host vs numpy: 16/16 bit-identical;
  native DFL decode vs `decode_yolo_raw`: 16/16 match. Over ZMQ (`e2e_sidecar.sh`): 19/19
  and 7/7 matched; counters accepted 50 / success 50 / zero 0 / rejected 0 / timeout 0.

### CPU and power

* **CPU:** with native C DFL decode (`hp_decode_dfl_heads`), zero-copy IPC receive and
  fused input validation, sidecar CPU is **4.6-4.9 core-ms/req** on S-320 and
  **4.1 core-ms/req** on T-320 (down from 7.3-8.2 core-ms/req on S-320). ONNX Runtime
  fp32 on S-320 on the same CPU: 45.9 core-ms (1 thread, 46 ms) and 62.6 core-ms
  (4 threads, 20 ms).
* **Power:** the only sensor readable without root is whole-APU socket power
  (amdgpu hwmon `PPT`) on a noisy host (+-2 W). Interleaved 4x baseline windows gave
  +3.9 W over idle (22.8 W idle -> 26.7 W) on S-320 against +11.5 W (1T ORT) and
  +20.5 W (4T ORT); the latest sidecar benchmark runs read +0.6 to +3.0 W over idle on
  S-320 and +1.8 W on T-320 (all within the +-2 W host noise band). The Radeon 780M
  running the same model was **not** measured.

### First request after an idle gap

The NPU is runtime-power-managed (`autosuspend_delay_ms=5000`). Measured through
the sidecar, each gap preceded by a warm request:

| idle gap | first request | next request |
|---|---|---|
| 1 s | 43.0 ms | 46.4 ms |
| 3 s | 43.2 ms | 41.3 ms |
| 8 s | 167.7 ms | 40.8 ms |
| 30 s | 187.4 ms | 48.0 ms |

After the device autosuspends, the first dispatch costs about 125-145 ms more.
Frigate's default zmq inference timeout is 200 ms, so a frame after a quiet
period has little margin. Options (not applied here, both are the operator's
call): `echo on > /sys/bus/pci/devices/<NPU>/power/control` on the host (root;
trades idle power), or a keep-alive. The manager does not currently enforce its
documented 150 ms inference budget (`INFERENCE_BUDGET_S` is defined but
unused; every request gets the 25 s operation deadline).

## What is and is not verified

* Verified on XDNA1 hardware: YOLOv9-S 320 and YOLOv9-T 320, cold compile through
  `prepare`, activation, stock-Frigate ZMQ wire contract with a stand-in client, readiness
  (`health --ready` exit 0), unsupported-model refusal (`e2e_unsupported.sh`), clean
  retire/respawn, refusals, late-reply handling, and N=300 benchmark runs.
* Verified on CPU / synthetic graphs only (not yet run on XDNA1 hardware): planner +
  `plan_exec.Exec` + native `hostpass.c` coverage for YOLOv9 M/C/E (`ADown`, `CBFuse`,
  `Resize x2/x4/x8`, `Sum`, `MaxPool 3x3 s2 p1`, unaligned `Slice`/`Split` coalescing,
  multi-consumer `copy` fallback), `640x640` input, and arbitrary class counts.
* Not verified: stock Frigate itself, real XDNA1 hardware runs for M/C/E or 640, Frigate+
  models, a long soak, multiple Frigate instances, power against the GPU.
* One NPU hardware context exists at a time on XDNA1, so a model switch
  retires the old worker before the new one starts (an explicit swap, never a
  hot swap).

Reproduce: `tools/xdna1/e2e_bench.sh` in the development container
([XDNA1.md](XDNA1.md)). Bring-up measurements: branch `xdna1-bringup-backup`,
`docs/XDNA1-FEASIBILITY.md`.
