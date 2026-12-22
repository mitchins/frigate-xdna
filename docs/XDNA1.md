# AMD XDNA1 NPU

Ryzen AI 7040 / 8040 (XDNA1 / `RyzenAI-npu1`, Phoenix and Hawk Point, PCI `1022:1502`).
Tested on one Ryzen 9 7940HS with stock Frigate 0.18.3. CI builds and rehearses the image but
publishes nothing; a separate manual candidate workflow can publish an explicit RC to
`ghcr.io/mitchins/frigate-xdna-xdna1` only after maintainer approval.

| | |
|---|---|
| Backend | `FXDNA_BACKEND=xdna1` (set by the image), open mlir-aie / Peano toolchain |
| Image | `packaging/xdna1/Dockerfile`, non-root, `fxdna serve` |
| Models | local YOLOv9 ONNX, static `[1,3,H,H]` float32, 320 or 640 |
| Results | [320](YOLOV9-320-XDNA1.md), [640](YOLOV9-640-XDNA1.md), [vs XDNA2](SCALING-COMPARISON.md) |
| Not supported | Frigate+ downloads, more than one resident model, other XDNA chips |

## Why XDNA1 and XDNA2 are separate images

- **Hardware stack.** XDNA2 uses AMD's audited vendor payload (XRT 2.25, FlexMLRT, VAIML
  compiler); XDNA1 uses the distribution's XRT and the open mlir-aie / Peano toolchain.
- **Licence scope.** The XDNA1 image contains no AMD proprietary vendor payload (none of the
  AMD EULA binaries used by XDNA2). It contains original project code under MIT,
  mlir-aie/llvm-aie-derived components under Apache-2.0 WITH LLVM-exception, and Ubuntu 26.04/
  XRT plus Python packages under their own package licences; those terms are not all the same.
  The XDNA2 image is distributed under the AMD EULA incorporated-distribution route. The two
  licence sets are not known to conflict, but merging them would put the AMD binaries in every
  XDNA1 pull and change the audited distribution scope, which needs a renewed component review.
  This is an engineering reading, not legal advice.
- **Inside each image** the compile and inference environments stay separate.
- **CI.** `build.yml` builds and rehearses this image on every PR without pushing it, including
  a loopback-registry candidate handoff rehearsal. The XDNA2 image needs the private vendor
  payload and is built only by `release.yml` (see [RELEASE.md](RELEASE.md)). Neither CI path
  runs on an NPU. The XDNA1 release dry run builds `linux/amd64` once, exercises the default
  non-root image with no device/network/source mount, runs one real CPU-only compile of a tiny
  deterministic ONNX graph, checks the streams, and uploads sanitised manifest/SBOM/inventory
  and distribution-evidence records (`image_digest: null`, `published: false`); see
  [RELEASE.md](RELEASE.md#xdna1-appliance-release-dry-run-open-07). A separate manual
  `xdna1-candidate.yml` workflow_dispatch path can publish an explicit `X.Y.Z-rc.N` candidate
  only after the guard, distribution gate and protected `xdna1-candidate` environment approval
  pass.

## How it differs from XDNA2

- No kernel module and no AMD vendor payload. The host's in-kernel `amdxdna` driver
  (mainline since Linux 6.14) and the distribution's XRT packages inside the container are used.
  Do **not** install AMD's `xrt_plugin*-amdxdna.deb`: it builds a DKMS module and installs
  firmware on the host.
- Models are compiled by this repository's planner and kernels
  (`src/frigate_xdna/backends/xdna1`), bf16 with fp32 accumulation. A compile takes 8-40 s,
  CPU only, and never opens the NPU.
- Work that stays on the CPU by design: image-to-plane split (with NaN/Inf check), max-pool
  and resize (`hostpass.c`), and the DFL detect head with NMS.
- Tested on: Debian 13 host (kernel `7.0.14-30-pve`), NPU firmware `1.5.5.391`, rootless
  Podman 5.4, Ubuntu 26.04 container (XRT 2.21.75).

## Supported models

YOLOv9 T/S/M/C/E at 320 and 640 (80 classes, [Frigate-route exports](https://github.com/oritromax/YOLOv9-onnx))
and the Frigate-trained [dbro](https://github.com/dbro/frigate-detector-edgetpu-yolo9) S/T/M/C.
The planner accepts NCHW float32 square inputs `[1,3,H,H]` (`64 <= H <= 1024`, `H % 32 == 0`),
any class count, and Conv, SiLU, Add, Sum, Concat, Slice/Split, AvgPool, MaxPool (3x3/5x5) and
nearest Resize (x1 to x16). Unsimplified exports are normalized on load. Anything else makes
`prepare` end as `UNSUPPORTED_CONTRACT` (exit code 5) before anything is built.

## Set up the host

```bash
packaging/xdna1/check_env.sh
```

You need `1022:1502`, `amdxdna` loaded, `/dev/accel/accel0` readable by you (add yourself to
`render`, then log in again), and firmware under `/lib/firmware/amdnpu/1502_00/`.

The NPU pins buffers, so the default 8 MiB locked-memory limit fails with
`mmap(...) failed (err=-11)`. On a GNOME/systemd desktop `limits.d` alone is not enough; set both:

```bash
printf '* soft memlock unlimited\n* hard memlock unlimited\n' \
  | sudo tee /etc/security/limits.d/99-amdxdna.conf
sudo mkdir -p /etc/systemd/system.conf.d /etc/systemd/user.conf.d
printf '[Manager]\nDefaultLimitMEMLOCK=infinity\n' \
  | sudo tee /etc/systemd/system.conf.d/99-amdxdna.conf /etc/systemd/user.conf.d/99-amdxdna.conf
```

Reboot (or log out and back in); in a new terminal `ulimit -Hl` prints `unlimited`.

## Run it

```bash
# build (repository root); builds locally, publishes nothing
podman build -f packaging/xdna1/Dockerfile -t xdna-appliance .

# the port is published on loopback only; there is no authentication on the endpoint
podman run -d --name fxdna --device /dev/accel/accel0 --group-add keep-groups --ulimit memlock=-1 \
  -e FXDNA_OFFLINE=true -v <data>:/data:U -v <models>:/models:ro -p 127.0.0.1:5555:5555 xdna-appliance

podman exec fxdna fxdna prepare local://<model> --wait      # compiles, CPU only
podman exec fxdna fxdna activate local://<model> --wait     # loads it on the NPU
podman exec fxdna fxdna health --ready                      # exit 0 only while serving
podman stop -t 60 fxdna                                     # graceful; never kill -9 a worker
```

`:U` lets the image's non-root user write the data volume under rootless Podman.
`FXDNA_OFFLINE=true` is required for `local://` references. Without the device node `serve`
refuses to start (no fake readiness).

With Docker Compose, add the overlay to the compose files from the README (same hardening,
local models only), then prepare and activate as above:

```bash
cd examples && docker compose -f compose.yaml -f compose.local.yaml -f compose.xdna1.yaml up -d xdna
docker compose exec xdna fxdna prepare local://<model> --wait
docker compose exec xdna fxdna activate local://<model> --wait
```

Run `tools/detect-npu.sh` once: it prints which image and compose overlay your host's NPU needs.

The overlay was run end to end with `podman-compose` 1.3.0 (rootless Podman 5.4.2; `docker compose`
itself was not run), with `FXDNA_MODELS=local://yolov9-s-v22-best_320`: the model was prepared at
start-up, the service then waited for Frigate, and a Frigate-style client (20 frames) activated it
(6/6 reference detections matched, `fxdna health --ready` exit 0). `down` removed the container and
left the device idle. Under rootless Podman the shipped `compose.yaml` needed three changes for that
run: `group_add: [keep-groups]` (a numeric `NPU_GID` is refused with `DEVICE_UNAVAILABLE`), no
`uid=`/`gid=` in the `/run` tmpfs options (Podman rejects them), and `restart: "no"` so a device fault
cannot restart-loop. Docker accepts the file as shipped.

Point Frigate at it like the XDNA2 sidecar (the same ONNX file must be visible to Frigate):

```yaml
detectors:
  xdna:
    type: zmq
    endpoint: tcp://<host>:5555
model:
  path: /config/models/yolov9-s-320.onnx
  model_type: yolo-generic
  width: 320
  height: 320
  input_tensor: nchw
  input_dtype: float
  labelmap_path: /labelmap/coco-80.txt   # your own label map for a fine-tuned model
```

Frigate can also upload the model over ZMQ (the handshake), which prepares and loads it without
`prepare`/`activate`.

## XDNA2 (compile-only)

The same open toolchain compiles the YOLOv9 models for XDNA2 (`npu2`, Strix class), with no
vendor payload and no device: set `FXDNA_XDNA1_TARGET=npu2`. **The service does not run them
yet.** With `npu2` selected, `prepare` works and activation is refused; no setting changes that.
Known limits of the build: 4 of the 8 columns, the 4x8x4 matmul shape appears to use half of
AIE2P's multiplier, and SiLU uses the native `tanh`, so ONNX Runtime accuracy checks must be
repeated there. Artifacts are cached separately from XDNA1 ones.

Before it loads an artifact, the worker checks that XRT lists exactly one device and that its
PCI id matches the target recorded in the artifact. Otherwise it refuses
(`UNSUPPORTED_DEVICE`) without registering the design on the NPU.

## Behaviour to know

- **Idle wake-up:** the NPU autosuspends after about 5 s idle; the first request after that
  takes 135-409 ms depending on the model, against Frigate's 200 ms default timeout. Keeping
  it awake (`echo on` into the NPU's `power/control`, as root) trades idle power for latency.
- **One NPU context at a time:** switching models retires the worker first; no hot swap.
- **A hung NPU is a fault, not a retry:** every dispatch waits at most 5 s; on expiry the
  worker reports `DEVICE_FAULT` and exits, the manager inhibits, and the operator recovers
  (`fxdna recover`; a module reload needs root). Non-finite output is treated the same way.
- Late replies are never delivered to a later request (replies are matched by request id).
- `fxdna host-info` reports the distribution's XRT version and the `xdna1-bf16-v1` recipe.

### Decode semantics across backends

Both backends return Frigate's `[20, 6]` rows `[class_id, score, y1, x1, y2, x2]`, descending
score, class-aware NMS. They differ in three edge cases; no change is pending (the vendor
worker is soak-tested and changing it needs renewed binary review). The XDNA1 side is pinned by
`tests/contract/test_decode_semantics.py`.

| | xdna1 | vendor (`native/src/postprocess_yolo.cpp`) |
|---|---|---|
| Score at exactly the threshold | rejected (`>`) | kept (`>=`) |
| Boxes outside the image | not clamped | clamped to [0, 1] |
| NaN/Inf in the model output | `ValueError`, request fails | rejected earlier (`DEVICE_FAULT`) |

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `FXDNA_BACKEND` | vendor | `xdna1` selects this backend (the image sets it; typos are refused) |
| `FXDNA_XDNA1_PYTHON` | running interpreter | interpreter with mlir-aie, llvm-aie, onnx (compile only) |
| `FXDNA_XDNA1_TARGET` | from the PCI id | build target, `npu` or `npu2`; only `npu` (XDNA1) can run. Unset, it is `npu` on XDNA1 or with no NPU visible; on an XDNA2 host the service refuses (`NOT_READY`) until `npu2` is set to compile |
| `FXDNA_XDNA1_JOBS` | 4 | parallel instruction-stream builds |
| `FXDNA_XDNA1_LIBS`, `FXDNA_XDNA1_XRT_ROOT` | `/usr/lib/x86_64-linux-gnu`, `/usr` | XRT locations for the worker |

`fxdna status` is a read-only offline view and always reports `ready: false`; the readiness
gate is `fxdna health --ready`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `mmap ... err=-11` | Memlock limit too low: redo the memlock step and log in again. |
| `xrt-smi` shows 0 devices | Shim missing or device not passed: check `--device` and `libxrt-npu2`. |
| `Permission denied` on `/dev/accel/accel0` | Add yourself to `render`, log in again, keep `--group-add keep-groups`. |
| `ERT_CMD_STATE_ABORT`, mailbox `-22`, "Command bo size too large" | Firmware mismatch. Tested with `1.5.5.391`. |
| `QUERY_TELEMETRY ... not supported`, `GET_ARRAY -EINVAL` | Driver older than the shim (seen on kernels <= 6.17 with a recent shim). Use an older XRT package. |
| `hw_context` creation fails (`ENODEV`) | Another process holds the NPU context. Only one exists at a time. |
| `prepare` ends `UNSUPPORTED_CONTRACT` (exit 5) | Unsupported operator, attribute or shape; the daemon log line `Preparation failed ... reason=UNSUPPORTED_MODEL: ...` names it. |
| `WORKER_ENV` on activate | The worker's interpreter lacks numpy / onnxruntime / pyxrt: check `FXDNA_XDNA1_PYTHON`. |
| Slow first request | NPU runtime autosuspend (see above). |

## Development

`make test` runs the hardware-free suites. The dev image (`packaging/xdna1/Dockerfile.dev`,
launched by `tools/xdna1/dev-container.sh`) is for hardware work; inside it:

```bash
tools/xdna1/e2e_sidecar.sh     # serve, prepare, activate, two Frigate-style client runs vs ONNX Runtime
tools/xdna1/e2e_bench.sh       # cold compile + the 300-request benchmark
tools/xdna1/e2e_unsupported.sh # a model the planner cannot plan must be refused (exit 5)
```

The scripts read `MODELS`, `IMAGES`, `WORK`, `VENV` and `MODEL_NAME` from the environment.
The appliance image's wheel contents are gated at build time (no `.so` in the wheel;
`libhostpass.so` is built by the builder stage and installed root-owned `0755`), and its Python
dependencies are installed with `pip --require-hashes` from `packaging/xdna1/requirements-*.txt`.

## Distribution evidence and release candidate

The image ships original project code under MIT (`/opt/fxdna/legal/LICENSE`), the
mlir-aie-derived kernel files and `mlir_aie`/`llvm-aie` wheels under Apache-2.0 WITH
LLVM-exception (`THIRD_PARTY_NOTICES.md` and `licenses/Apache-2.0-with-LLVM-exception.txt`),
and Ubuntu 26.04 packages — including distribution XRT (`libxrt*`, `python3-xrt`) — plus
Python wheels under their respective package licences. It does not contain the AMD proprietary
vendor payload used by the XDNA2 image.

`packaging/xdna1/component-map.json` is the static component map/notice inventory.
`packaging/xdna1/distribution-review.json` records the reviewed inventory/package-evidence
fingerprints and notice hashes. Each build generates `distribution-evidence.json`, which reconciles the
finished image's actual OS and both Python-environment inventories against the SBOM, maps
each component version to installed licence evidence (Ubuntu copyright text hashes, wheel
metadata/licence-file hashes, project/derived file hashes, bundled libraries and allowed
upstream fixture manifest digest), records source-provision references and how they will be
met, and lists unresolved items with evidence needed. A valid SBOM or this evidence is not
redistribution approval.

Candidate publication stays blocked while there are unresolved distribution items or
unreviewed package/evidence drift (including changed installed copyright text, wheel metadata,
licence-file or source-reference fingerprints). The manual `xdna1-candidate.yml` workflow_dispatch path
requires an unused `X.Y.Z-rc.N` version, the exact reviewed main SHA, green CI and SonarCloud,
the approval token, the protected `xdna1-candidate` environment and the
`XDNA1_CANDIDATE_PUBLISH_ENABLED=true` repository variable (disabled by default). It builds
once, runs the shared checks, pushes only `ghcr.io/mitchins/frigate-xdna-xdna1:<version>` (no
`latest`/stable aliases), records the registry digest, attaches provenance/SBOM attestations,
and pulls that exact digest on a fresh runner to verify identity, image configuration and the
packaged library. A failed post-push check leaves the candidate unqualified; there is no
overwrite or rebuild. See [RELEASE.md](RELEASE.md#xdna1-release-candidate-open-08) for
dispatch inputs, environment protection and tester-access notes.

## Known gaps

- Stock Frigate was run on 0.18.3 only (about 6 minutes, 8 cameras, S-320); not on 0.18.0, and `make test-frigate-e2e` is unimplemented.
- The compose overlay was run with `podman-compose` and the changes above, not with `docker compose`.
- `mlir_aie` / `llvm-aie` come from nightly wheel indexes: sha256-pinned, but old builds can
  disappear.
- The kernel log was checked by hand by the host owner (nothing XDNA-related for the earlier runs; nothing alarming for the compose run), not captured.

## Licensing

Some files under `src/frigate_xdna/backends/xdna1/kernels` are adapted from
[mlir-aie](https://github.com/Xilinx/mlir-aie) examples (Apache-2.0 WITH LLVM-exception,
Copyright AMD) and keep their notices; the licence text is in `licenses/`, and
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) lists which files and components are
involved. The project source licence is MIT (`LICENSE`); it does not cover Ubuntu/XRT
packages, Python wheels or derived components, whose installed evidence and terms are
recorded by the distribution-evidence process above.
