# XDNA2 (npu2) open-toolchain qualification — OPEN-02B

Status: **revision frozen for hardware qualification; hardware on HOLD.**

The success criterion — demonstrated physical XDNA2 execution with correct
YOLOv9 results on the open toolchain — is **not yet met**. Everything up to
the device write is complete and frozen; the hardware stage waits on
host-side clearance (see "Hardware hold").

## Frozen revision

| | |
|---|---|
| branch | `xdna1-open02a` (PR #54, do-not-merge) |
| head | `1b5a498ff1632448d0ac2ad4087672b08ce8b2d3` |
| image | `ghcr.io/mitchins/frigate-xdna@sha256:e7bd9b42b2c81caa0c26bb2fb52ab1bf9feaf6f79313973904668f479aa8a420` |
| tag | `xdna1-experimental-1b5a498` |
| embedded runtime | XRT 2.21.75, libxrt_driver_xdna 2.21.75 |

An earlier pin at `8f92e2d`/`81183b4` was superseded by Sonar cleanups; the
gate, planner and runtime semantics did not change between them. The frozen
image is the one the offline qualification below was run in.

## Reconciliation onto the contributor's head (A)

PR #47's head at the time of writing this task was `c38b581`. The contributor
force-pushed again at 2026-12-15T01:02Z to `4498503` — a follow-up explicitly
addressing this PR's SonarCloud findings (kernel lambda late-binding fix,
parameter grouping, pipeline renames, stream-simulator cleanups). The gate,
validation and parity tooling from #52/#54 were re-applied onto `4498503`
with no conflicts; every contributor fix is preserved. The delta
`c38b581..4498503` was reviewed: it is his domain, no gate hunk overlaps.

The contributor's response on #53 was read: he cleared the worker and
`hostpass.c` debt and deliberately left `mm_bias_silu_bf16.cc` unchanged
because extracting a helper changes the Peano core ELF hashes and he chose
to keep the hardware-validated XDNA1 ELFs byte-identical. That choice is
independently supported by the reproducibility result below.

## Safety gate (B)

Two gates before any xclbin registration or hardware-context creation:

1. **sysfs** (`hardware.check_ready`): exactly one accelerator device, it
   is the configured device, its PCI id is readable, supported and equal to
   the artifact target's (`npu` → 1022:1502, `npu2` → 1022:17f0), and the
   configured device **node** exists and is accessible.
2. **XRT identity** (`hardware.check_xrt_device`): after `pyxrt.device(0)`
   opens, XRT must enumerate exactly one device and its BDF must equal the
   configured accelerator's sysfs BDF.

Refusals are converted to the worker-error contract at activation (existing
inhibit policy) and to an environment error in the parity tool. Against this
host's real sysfs and node: an `npu` (XDNA1) artifact is refused `MISMATCHED`
on the `1022:17f0` device; an `npu2` artifact is accepted.

The node check was added during this task: a device-free dry run of the
parity harness inside the pinned image, **without** `--device`, showed the
sysfs check passing (a container sees the host's sysfs) while `pyxrt` then
failed with "No such device with index '0'". `check_ready` now refuses
`MISSING` when the configured node is absent or inaccessible (a stat check
only; nothing is opened). Re-run in the frozen image, that path now exits 2
with `hardware gate refused [MISSING]: ... the device node ... does not
exist here; pass the device through`, with no traceback and no evidence file.

Device-free cross-compilation of both targets is retained. 19 gate tests use
mocked sysfs (a real device symlink for the BDF) and a recording pyxrt;
every refused path asserts zero xclbin registrations and zero hardware
contexts. Because this host has the real `/dev/accel/accel0` and tests run
as root, accepted-path nodes are temporary files named `accel0` and absent
nodes are such a path after removal — the tests no longer assume the real
node is missing.

## Parity harness (B)

`tools/xdna1/npu_head_parity.py` compares the raw head tensors the device
computes against an ONNX Runtime CPU run of the full source model. Fixed in
this task:

- **Zero compared heads can no longer PASS.** An empty expected list now
  returns FAIL; previously the empty loop left the result untouched.
- The **expected heads are the detect head's declared inputs**; a head
  missing from the NPU or from ORT fails, as do undeclared extras. NPU
  heads **and** ORT references must be finite. An all-zero reference is
  compared by absolute difference (documented choice), not division by ~0.
- The **npu2 opt-in** must be stated and equal the artifact's target before
  anything loads; it is recorded in the output and the `.npz`. A mismatch
  exits 2, not FAIL.
- **Complete SHA-256** recorded: artifact, source model, and the xclbin /
  head / weights members inside the artifact, plus the hostpass library.
- **The packaged `libhostpass.so` is required.** The resolver must land next
  to the installed module; a build-from-source fallback is refused. The
  `../../src` `sys.path` insert is removed so a checkout cannot shadow the
  installed package. Verified in the runtime image: the worker's resolver
  picks `/opt/fxdna/venv/.../backends/xdna1/libhostpass.so`
  (`sha256 467ec523b38854f1871df33ab090490bdff0127648f13edbfb8d06e89a582fcf`, root 0755), not a cache build.
- Exit codes are unambiguous: environment/usage errors exit 2 with a
  message (never a traceback with exit 1); exit 1 is reserved for a
  compared FAIL.

11 hardware-free tests pin the refusal logic (the packaged-library test
skips if a checkout happens to carry one; the positive case is the in-image
verification above).

## Offline qualification in the exact frozen image (C)

Built and pinned from the frozen source, then — not trusting a separate CI
build — compiled, simulated and validated **in that image by digest**:

| | T320 | C320 |
|---|---|---|
| source SHA-256 | `338ba4addc585da4d19ca59624cc51d9ff8aa8ef1e7675b5b5f9e456fa5ea4ce` | `c7009a1cf132aa2659214b9143f9d5d580da3e95e82b9b39baaa94d7d485c3d4` |
| compiler argv target | `npu2` | `npu2` |
| DONE-line target / wall | `npu2` / 9.6 s | `npu2` / 13.6 s |
| xclbin SHA-256 | `ed4d2e7c63329e65efb7d3cb9444deadb36ecb12c7b779a03dfcc1336ccb0e98` | `fb172ecda9bfb54cb7136c127e7500a2f85cce02e4b023a5b17f29ae2be8f094` |
| artifact SHA-256 / bytes | `77fb2384f9485ac9974699d415073448d512a4a1806b4b9aee5b980f598f441e` / 7,966,720 | `f69f2d9fa4788097b772dfec2eabd90e7418ad4c63e441de545b894c89d4fa17` / 54,568,960 |
| stream simulator | exit 0, 10/10 segments, 0 problems | exit 0, 15/15 segments, 0 problems |
| validator (expect npu2) | VALID target=npu2, 185 layers, 3,474,432 weight elems | VALID target=npu2, 163 layers, 26,598,400 weight elems |
| validator (expect npu) | refused, exit 1 | refused, exit 1 |

No XDNA1 artifact was reused. Evidence: `/mnt/downloads/fxdna-open02a/`
(`frozen-final/SUMMARY.txt`, compile/check/validate logs, artifacts).

### Reproducibility (measured, T320, two complete builds in this image)

- instruction streams: **10/10 byte-identical**
- core ELFs: **160/160 byte-identical**
- xclbin: **76 differing bytes**, in five small clusters in the header
  (bytes 297–432) and trailer (237353–240107) regions of a 242663-byte file;
  the body is identical
- artifact: different SHA-256 (the xclbin metadata is inside it)

So an artifact is not identified by its hash across builds, but it **is**
identified by its instruction streams and core ELFs: a hardware-qualified
artifact can be matched to any other build of the same source and image by
those. This also supports the contributor's decision to keep the core ELFs
byte-identical rather than restyle that kernel.

## Sonar (reassessed)

On the reconciled head the finding count went from 50 to **3**, all in the
contributor's files with documented reasons:

- `mm_bias_silu_bf16.cc` (`cpp:S134`, `cpp:S1117`): deliberately left to
  keep the Peano core ELF hashes byte-identical (his #53 note; corroborated
  by the reproducibility result).
- `plan_io.py` (`S8707`): the artifact path is the operator's input by
  design; he noted it originates from the validator's call into `read`.

The gate, validation and parity tooling contribute no open findings. One
`S8707` on the parity tool was marked a false positive with justification
(operator CLI; path resolved and checked before any open; same pattern as
`test_hostpass.py`).

## Hardware hold (D)

The `1022:17f0` device is present and visible in the container (read-only
`xrt-smi examine`: one device `[0000:c3:00.1] RyzenAI-npu5`, XRT 2.21.75,
FW 1.1.2.65). Two host-side items keep it on HOLD:

1. **Unidentified live NPU contexts.** The device report lists hardware
   contexts under host PIDs 1389594 (ctx 1, 168,221 submissions) and
   1443991 (ctx 1–5, 0 submissions), neither visible in this container's
   PID namespace. Registering a never-run-on-hardware AIE2P xclbin beside
   them is not cleared until their owner is identified on the host
   (`ps -o pid,etimes,cmd -p 1389594,1443991`).
2. **Host monitoring.** `dmesg` and debugfs are not visible from this
   sandbox and the NPU function exposes no AER counters; "MC28" could not be
   mapped to any surface available here and must be read on the host.

BIOS 03.06 is accepted as the baseline (recorded as O-005 in
`docs/COMPATIBILITY.md`); it is not a hold item. No BIOS, firmware or kernel
change is made.

### Escalation once cleared (isolated sandbox, no auto-retry)

T320 single inference → ORT parity → smoke → gentle → C320 single inference
and parity → smoke → gentle. Stop on device errors, abnormal kernel events,
hangs, unexpected numerical results or resets; preserve evidence; inhibit;
never retry automatically. No production change, unrelated process
termination or merge.
