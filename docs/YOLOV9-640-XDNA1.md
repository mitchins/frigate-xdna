# YOLOv9 640 on XDNA1 (Phoenix, Ryzen 9 7940HS, 2026-12-16)

Scope: YOLOv9 T/S/M/C/E at **640 only** on one XDNA1 host, through the XDNA1 backend
(`xdna1-bf16-v1`), plus dbro's Frigate-trained S/M/C (18 classes). Side-by-side with XDNA2:
[SCALING-COMPARISON.md](SCALING-COMPARISON.md). 320 results: [YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md).
Method, host and runtime match the 320 report (offline `check_stream.py` = 0 problems across
every segment, appliance image, `prepare` -> `activate` -> `health --ready` = 0 -> N=300 + 20
warmup, one fixed tensor, CPU from the container's cgroup `cpu.stat`, then 20 real frames against ONNX
Runtime fp32). `BENCH_SIZE=640`. Not run: stock Frigate, a Frigate replay, power.

Measured on 2026-12-16 on the appliance image built from this change. The host was also running
virtual machines: the 1-minute load was 3–7 at the start and end of each model's run.

## Results

| Var | ONNX SHA-256 | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | 640/320 p50 | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|---|
| T | `580b4520…` | 14.9 | 9.4 | 51.25 / 55.29 / 57.07 | 19.2 | 15.5 | 2.7x | 13/13 | 197 ms |
| S | `f63d58e1…` | 15.2 | 22.3 | 64.61 / 69.39 / 73.79 | 15.3 | 17.1 | 2.7x | 23/23 | 195 ms |
| M | `5f64f655…` | 19.7 | 49.5 | 111.31 / 129.73 / 142.03 | 8.8 | 25.9 | 3.0x | 24/24 | 280 ms |
| C | `3e9cf461…` | 17.3 | 56.1 | 126.71 / 132.20 / 139.21 | 7.8 | 27.8 | 3.1x | 26/26 | 251 ms |
| E | `9700852b…` | 40.1 | 137.4 | 270.86 / 278.07 / 281.39 | 3.7 | 54.4 | 3.0x | 32/32 | 409 ms |

dbro v2.2 (Frigate-trained, 18 classes):

| Var | ONNX SHA-256 | prep s | .rai MB | ZMQ p50 / p95 / p99 (ms) | Sustained req/s | CPU (core-ms) | Accuracy vs ORT | First request after idle |
|---|---|---|---|---|---|---|---|---|
| S | `a2fffd93…` | 17.6 | 16.4 | 50.54 / 53.21 / 55.02 | 19.5 | 8.8 | 8/8 | 189 ms |
| M | `ef25f4bd…` | 16.4 | 49.4 | 104.98 / 118.29 / 125.21 | 9.3 | 18.1 | 8/8 | 250 ms |
| C | `f2ab4456…` | 17.6 | 56.0 | 118.94 / 123.37 / 126.98 | 8.3 | 19.9 | 9/9 | 245 ms |

The 640/320 ratios use the 2026-12-16 320 sweep.

Full SHA-256 (oritromax/YOLOv9-onnx, 80 classes):
T `580b45204e6edbf1f134bc40a3cdce4b13a500f0f2b13b11caa6071216ccd6e3`,
S `f63d58e1f047e961100fb6ba5d085d83c46e7f67c2959e2e69f704f92ab5e700`,
M `5f64f655d8f3f2f59794befec8c77b4bc66ac383d2c1237e92451131dedaed13`,
C `3e9cf46173e788960e263e74cf0a240631d463b8445c50655f6cb144bb3899e1`,
E `9700852bc06cd68f2ebfdb818b5a1fa34e9958ec15e957b51591653995d234de`.
dbro v2.2: S `a2fffd93c6574f87a45122c0d06d5627103fe7c3f2c3fbd202e3d9bcc49d3cdb`,
M `ef25f4bd27bab96e9d4271daf722f48e28b15a2ea08033a888f3b914b80c04cf`,
C `f2ab445655ab601829871c12661837630b8f839365ed70837ae3991262af932f`.

Every run: `health --ready` = 0, no inhibition, no faults, "wrongly zero" replies 0, clean stop,
device idle afterwards. Peak compile RSS was not measured.

## Verdict

* All eight 640 graphs prepare in 14.9–40.1 s, pass `check_stream.py` with 0 problems, and match
  ONNX Runtime on every reference detection (`RESULT: PASS`, 0 wrongly zero replies).
* 640 costs 2.7–3.1x the 320 latency.
* Against Frigate's default 200 ms zmq timeout, **T (51.3 ms), S (64.6 ms), dbro S (50.5 ms),
  M (111.3 ms), dbro M (105.0 ms), C (126.7 ms), and dbro C (118.9 ms)** all stay under 200 ms on
  warm requests; **E-640 (270.9 ms)** still exceeds it. The first request after idle exceeds
  200 ms for M/C/E-640 and dbro M/C (`245–409 ms`). T, S and dbro S are at the limit
  (`189–197 ms` after the 20 s window, and up to `206 ms` after an 8 s gap).
* **Recommendation:** use 320 on XDNA1 ([YOLOV9-320-XDNA1.md](YOLOV9-320-XDNA1.md)); Frigate
  crops the motion region to the detector size, so 640 mainly adds latency here. When 640 is
  needed, S-640 (`15.3–19.5 req/s`) or M/C-640 (`7.8–9.3 req/s` when kept awake) run reliably
  under the timeout.
