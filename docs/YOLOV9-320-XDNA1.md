# YOLOv9 320 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-16)

Scope: YOLOv9 T/S/M/C/E at 320 (80-class Frigate-route exports), dbro's Frigate-trained S/M/C
(18 classes) and the WongKinYiu T/C exports on **one XDNA1 host**, through the XDNA1 backend
(`xdna1-bf16-v1`, `FXDNA_BACKEND=xdna1`). Side-by-side with XDNA2:
[SCALING-COMPARISON.md](SCALING-COMPARISON.md). 640 results: [YOLOV9-640-XDNA1.md](YOLOV9-640-XDNA1.md).
No 24 h soak.

Measured on 2026-12-16 on the appliance image built from this change
(`packaging/xdna1/Dockerfile`, [XDNA1.md](XDNA1.md)). The host was also running virtual machines:
the 1-minute load was 3.5–8.9 at the start and end of each model's run.

Method: offline compile and `check_stream.py` (0 problems on every segment), then a fresh data
directory per model -> `prepare --wait` -> `activate --wait` -> `health --ready` = 0 -> ZMQ
handshake with the Frigate wire contract -> known-crop inference -> fixed-tensor sequential
benchmark (N=300 + 20 warmup, one 1x3x320x320 float32 tensor, CPU from the appliance container's
cgroup: `cpu.stat` `usage_usec` read around the driver run and divided by all 320 requests) ->
20 real frames compared with ONNX Runtime fp32. p50/p95/p99 are client-observed per-request
latencies; sustained req/s is N/total. Driver: `tools/xdna1/bench_sidecar.py` and
`frigate_client.py`; the client is a protocol stand-in, not stock Frigate.

## Host and runtime

```text
CPU/APU:     Ryzen 9 7940HS (Phoenix)
NPU:         1022:1502 rev 0x00, subsystem 1f4c:b002, XDNA1 (AIE2, 4 usable columns)
board/BIOS:  "Venus series" F7BSC, AMI 1.09 (2023-11-20)
kernel:      7.0.14-30-pve (in-kernel amdxdna)
NPU FW:      1.5.5.391
power:       control=auto, autosuspend_delay_ms=5000

Runtime (appliance image; nothing installed on the host)
  XRT / shim:  2.21.75 (Ubuntu 26.04 packages libxrt-npu2, python3-xrt)
  toolchain:   mlir-aie 1.4.6.dev116+g0b57a9b, llvm-aie 22.0.0.2026120415+f09f544d
  recipe:      xdna1-bf16-v1 (bf16 weights/activations, fp32 accumulation)
```

## Results

80-class exports from [oritromax/YOLOv9-onnx](https://github.com/oritromax/YOLOv9-onnx) (same sizes
as the XDNA2 files, different hashes):

| Var | ONNX SHA-256 | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| T | `dd182859…` | 15.6 | 8.0 | 18.95 / 22.40 / 27.32 | 50.4 | 6.2 | 15/15 | 158 ms |
| S | `d5647702…` | 16.5 | 20.7 | 23.66 / 27.62 / 32.77 | 40.4 | 7.4 | 21/21 | 173 ms |
| M | `047ceb5d…` | 18.4 | 47.9 | 37.73 / 40.93 / 44.76 | 26.0 | 11.8 | 27/27 | 174 ms |
| C | `577a8d6e…` | 19.7 | 54.5 | 41.51 / 46.26 / 51.72 | 23.4 | 12.5 | 23/23 | 193 ms |
| E | `836dd820…` | 34.0 | 133.3 | 89.05 / 97.27 / 101.49 | 11.1 | 26.5 | 26/26 | 237 ms |

dbro v2.2 (Frigate-trained, 18 classes), from
[dbro/frigate-detector-edgetpu-yolo9](https://github.com/dbro/frigate-detector-edgetpu-yolo9):

| Var | ONNX SHA-256 | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| S | `50a97658…` | 14.9 | 14.9 | 17.68 / 19.20 / 23.89 | 54.5 | 4.1 | 6/6 | 152 ms |
| M | `5ddaa527…` | 16.4 | 49.1 | 38.05 / 39.90 / 42.41 | 25.8 | 6.6 | 7/7 | 187 ms |
| C | `cce32112…` | 23.0 | 54.4 | 39.92 / 42.23 / 45.27 | 24.7 | 10.8 | 7/7 | 171 ms |

WongKinYiu exports supplied with #46, the same public files as the XDNA2 table in
[YOLOV9-320-SCALING.md](YOLOV9-320-SCALING.md):

| Var | ONNX SHA-256 | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| T | `338ba4ad…` | 16.8 | 8.0 | 17.00 / 19.45 / 22.24 | 56.1 | 4.1 | 15/15 | 163 ms |
| C | `c7009a1c…` | 27.0 | 54.5 | 39.33 / 42.88 / 45.50 | 24.9 | 11.3 | 23/23 | 178 ms |

Full SHA-256 (oritromax):
T `dd1828592a0e83c0735f92ff00da28f611457477e6919db092783ef4f3884083`,
S `d56477025ce2b74d21cd04e48454a983d44df4aae443e6f4ae2d92d27eab3e67`,
M `047ceb5ddef22f5c818b08afdb816a559a42a5b76b45fece79e710ba33cd11d6`,
C `577a8d6ebde75a51718888ff9a57359e453e648bfdaae4baed6577d1e2bdc72f`,
E `836dd82022f37170f25971ea6e8f69376e1ef468d5b6b2f0e05271e5fa60311d`.
dbro v2.2:
S `50a97658a7522187260f4f9f8ab71b0db2eecea23f6111127492b62b524b3bd7`,
M `5ddaa527020b2d88f40ff641db7210cfab5677db2f834b1eb6bfaf2fa932c2e9`,
C `cce32112e317aa1c338eff0a09574c1ca361b0141726f3d116d518f942899271`.
WongKinYiu:
T `338ba4addc585da4d19ca59624cc51d9ff8aa8ef1e7675b5b5f9e456fa5ea4ce`,
C `c7009a1cf132aa2659214b9143f9d5d580da3e95e82b9b39baaa94d7d485c3d4`.

Every run: `health --ready` = 0, no inhibition, no faults, "wrongly zero" replies 0, clean stop,
device idle afterwards. Peak compile RSS was not measured.

## First request after an idle gap

The NPU is runtime-power-managed (`autosuspend_delay_ms=5000`). `dbro` S-320, each gap preceded by
a warm request:

| idle gap | first request | next request |
|---|---|---|
| 1 s | 17.8 ms | 18.0 ms |
| 3 s | 18.6 ms | 19.4 ms |
| 8 s | 164.8 ms | 17.7 ms |
| 30 s | 143.4 ms | 17.6 ms |

Frigate's default zmq inference timeout is 200 ms, so a frame after a quiet period has little
margin, and E-320 exceeds it. Options (not applied here, both are the operator's call):
`echo on > /sys/bus/pci/devices/<NPU>/power/control` on the host (root; trades idle power), or a
keep-alive. The manager does not currently enforce its documented 150 ms inference budget
(`INFERENCE_BUDGET_S` is defined but unused; every request gets the 25 s operation deadline).

## Verdict and recommendation

* **All five 80-class variants, dbro S/M/C and WongKinYiu T/C run end to end on XDNA1 under
  Frigate's default 200 ms zmq timeout on warm requests** (`17.00–89.05 ms` p50).
* **Practical choice on XDNA1: S-320** (`40.4–54.5 req/s`, `17.68–23.66 ms`), or **M-320 / C-320**
  (`23.4–26.0 req/s`, `37.73–41.51 ms`) when detection quality matters more. **E-320** (`11.1 req/s`,
  `89.05 ms`) is viable if the NPU is kept awake or occasional idle-wake timeouts are
  acceptable.
* Size the detector from the measured req/s against your own camera count, frame rate and motion
  gating; no claim is made for eight cameras at 15 fps on the larger variants. Quality figures are
  upstream's COCO AP at 640; none was measured here.

## What is and is not verified

* In this run: the models above, cold `prepare`, activation, the Frigate ZMQ wire contract with a
  stand-in client, readiness (`health --ready` exit 0) and N=300 benchmarks.
* On earlier builds only: unsupported-model refusal (`e2e_unsupported.sh`), retire/respawn, and
  about 6 minutes of stock Frigate 0.18.3 with S-320 as a third detector.
* 640x640: see [YOLOV9-640-XDNA1.md](YOLOV9-640-XDNA1.md). Other class counts: CPU / synthetic only.
* Not verified: stock Frigate 0.18.0, Frigate+ models, a long soak, multiple Frigate instances,
  power.
* One NPU hardware context exists at a time on XDNA1, so a model switch retires the old worker
  before the new one starts (an explicit swap, never a hot swap).

Reproduce: `tools/xdna1/bench_sidecar.py` and `frigate_client.py` against the appliance image
([XDNA1.md](XDNA1.md)).
