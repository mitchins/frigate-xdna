# XDNA2 vs XDNA1: YOLOv9 scaling

The only page where the two platforms share a table. Per-platform results, setup and
caveats live on their own pages:

| | XDNA2 (Ryzen AI Max, Strix Halo) | XDNA1 (Ryzen 7040/8040, Phoenix / Hawk Point) |
|---|---|---|
| Results | [320](YOLOV9-320-SCALING.md), [640](YOLOV9-640-SCALING.md) | [320](YOLOV9-320-XDNA1.md), [640](YOLOV9-640-XDNA1.md) |
| Setup | [README](../README.md) | [XDNA1.md](XDNA1.md) |

Same protocol on both (fresh cache, `prepare`, `activate`, N=300 + 20 warmup sequential
requests, one fixed tensor over ZMQ). Weights: the XDNA1 runs use the 80-class Frigate-route
exports of [oritromax/YOLOv9-onnx](https://github.com/oritromax/YOLOv9-onnx), which have the
same sizes as the XDNA2 files but different hashes. Hosts differ (Strix Halo vs one
Ryzen 9 7940HS), so this is a platform comparison, not a controlled one.

## 320x320

XDNA1 p50/req/s and 640 from 2026-12-16; XDNA2 from 2026-09-24.

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | 7.37 ms | 134.0 | 18.95 ms | 50.4 | 2.6x |
| S | 8.98 ms | 110.3 | 23.66 ms | 40.4 | 2.6x |
| M | 13.13 ms | 75.4 | 37.73 ms | 26.0 | 2.9x |
| C | 14.09 ms | 70.6 | 41.51 ms | 23.4 | 2.9x |
| E | 69.36 ms | 14.4 | 89.05 ms | 11.1 | 1.3x |

## 640x640

| Var | XDNA2 p50 | XDNA2 req/s | XDNA1 p50 | XDNA1 req/s | XDNA1 slower |
|---|---:|---:|---:|---:|---:|
| T | refused (non-finite probe, twice) | - | 51.25 ms | 19.2 | - |
| S | 20.00 ms | 49.8 | 64.61 ms | 15.3 | 3.2x |
| M | 34.44 ms | 28.9 | 111.31 ms | 8.8 | 3.2x |
| C | 35.19 ms | 28.3 | 126.71 ms | 7.8 | 3.6x |
| E | 224.81 ms | 4.4 | 270.86 ms | 3.7 | 1.2x |

## Cold compile

XDNA1 figures are wall-clock `prepare` times from the 2026-12-16 sweeps.

| Var | XDNA2 320 | XDNA1 320 | XDNA2 640 | XDNA1 640 |
|---|---:|---:|---:|---:|
| T | 434.0 s | 15.6 s | refused | 14.9 s |
| S | 547.4 s | 16.5 s | 906.1 s | 15.2 s |
| M | 595.8 s | 18.4 s | 1190.8 s | 19.7 s |
| C | 631.8 s | 19.7 s | 941.3 s | 17.3 s |
| E | 968.9 s | 34.0 s | 1498.5 s | 40.1 s |

## What differs in practice

* **Recommended model:** C-320 on XDNA2 (the quality/performance inflection); S-320, or
  M-320 / C-320 if quality matters more, on XDNA1: T/S/M/C/E-320 (`18.95–89.05 ms`) and T/S/M/C-640
  (`51–127 ms`) all fit under Frigate's 200 ms default zmq timeout on warm requests, while E-640
  (`271 ms`) exceeds it. Keep the NPU awake if first-after-idle timeouts (`135–409 ms`) matter.
* **Capacity:** XDNA1 sustains 11.1–50.4 req/s at 320 (up to 56.1 req/s on the WongKinYiu T-320 export)
  and 3.7–19.5 req/s at 640; XDNA2 sustains 14–134 req/s at 320. Size the detector from the
  measured req/s against your own camera count, frame rate and motion gating.
* **Compile:** XDNA1's open toolchain prepares a model in 15–40 s; XDNA2's vendor flow takes 7–25 minutes.
* **First request after an idle gap:** 135–409 ms on XDNA1 (runtime autosuspend); not
  characterized on XDNA2.
* Power was not measured on XDNA2; on XDNA1 only a noisy whole-APU sensor was read.
