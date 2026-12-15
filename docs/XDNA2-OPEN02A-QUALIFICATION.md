# XDNA2 (npu2) open-toolchain qualification — OPEN-02A

Status: **offline qualification complete; hardware mission stopped
before the first device write on two host preconditions.** No merge,
no production change, no BIOS change, no automatic retry.

Mission: correct execution of a YOLOv9 model on the Strix Halo XDNA2
device (`1022:17f0`) with the open toolchain. Compilation, mock tests
and green CI do not constitute completion; the hardware stage is the
success criterion and has not run.

## Source and reconciliation (A)

- PR #47 head `ab4550a` (rebased; the contributor's latest stream
  simulator, worker and functional fixes). Earlier `75ba932` is
  superseded.
- The hardware gate from #52 (`6d7d405`) re-applied onto `ab4550a`
  as branch `xdna1-open02a` (PR #54, do-not-merge). It applied
  cleanly, including the reworked `npu_pipeline.py`.
- Reconciled tree: 125 planner/worker/stream/gate tests green,
  including the contributor's new `test_xdna1_check_stream.py`
  (`test_prior_review_findings`, `test_header_position_and_identity`,
  `test_full_output_queue_checks_input_amounts`,
  `test_awaiting_a_batch_requires_b`,
  `test_wide_b_walks_split_above_1023_tiles`), which cover the
  stream-admission and walk/shim-limit findings raised on the previous
  head. Those findings are therefore addressed by the contributor and
  were not re-applied. ruff clean.

## Safety gate (B)

Offline compilation target selection and runtime hardware validation
are separate. Before any xclbin registration or hardware-context
creation:

1. sysfs gate (`hardware.check_ready`): exactly one accelerator
   device, it is the configured device, its PCI id is readable,
   supported, and equals the artifact target's PCI
   (`npu` → 1022:1502, `npu2` → 1022:17f0). Fail-closed reasons
   MISSING / UNIDENTIFIABLE / AMBIGUOUS / UNSUPPORTED / MISMATCHED.
2. XRT identity gate (`hardware.check_xrt_device`), after
   `pyxrt.device(0)` is opened: XRT must enumerate exactly one device
   and its BDF must equal the configured accelerator's sysfs BDF.
   Configured node, physical PCI and selected XRT device all agree or
   the handle is dropped and the pipeline refuses.

Refusals are converted to the worker-error contract at activation
(existing inhibit policy, never an auto-retry). Device-free
cross-compilation of both targets is retained. 17 gate tests use
mocked sysfs (with a real device symlink) and a recording pyxrt; every
refused path asserts zero xclbin registrations and zero hardware
contexts.

Artifact validation (`tools/xdna1/validate_offline_artifact.py`)
reports explicit named errors: target mismatch, missing or empty
instruction-stream member, weight byte count disagreeing with the
manifest or with the reloaded runtime plan.

NPU head-tensor capture (`tools/xdna1/npu_head_parity.py`): loads the
artifact through the production worker path (both gates), runs one
seeded input on the device, captures the raw head tensors
(`pipe.head_inputs_native`) and compares them tensor-for-tensor with
an ONNX Runtime CPU run of the full source model; saves `.npz`
evidence. The CPU executor harness alone did not prove the device.

## Offline qualification (C)

Fresh image built from the reconciled source and pinned:

    ghcr.io/mitchins/frigate-xdna@sha256:7d3aa60d3382db2a14244e440e6aca0a68fa674cd646be53027545f4ad56c850
    tag xdna1-experimental-df14000  (XRT 2.21.75, libxrt_driver_xdna 2.21.75)

Pinned at the tested tip `df14000`. An earlier pin at `ecad219`
(`sha256:91f31160…0c59`) differs only in docs and in the
`npu_head_parity.py` tool; gate, planner and runtime sources are
byte-identical between the two.

Both exports compiled device-free with `FXDNA_XDNA1_TARGET=npu2`;
no XDNA1 artifact was reused. Evidence: CI run 49424487687 (the pin run), artifact
`xdna2-npu2-compile-evidence`, copy in
`/mnt/downloads/fxdna-open02a/offline-ci-final/`.

| | T320 | C320 |
|---|---|---|
| source SHA-256 | `338ba4ad…5ea4ce` | `c7009a1c…485c3d4` |
| compiler DONE-line target | npu2 | npu2 |
| compile wall | 13.2 s | 20.6 s |
| xclbin SHA-256 | `b5b1ee4d…eb6ae` | `3a8550b3…f0f53` |
| artifact SHA-256 / bytes | `ebd0af0a…4153` / 7,966,720 | `8b6ed9b0…a847` / 54,568,960 |
| stream simulator (`check_stream.py`) | 0 problems, 10 segments | 0 problems, 15 segments |
| validator | VALID target=npu2, 185 layers, 3,474,432 weight elems | VALID target=npu2, 163 layers, 26,598,400 weight elems |

Artifact and xclbin hashes are NOT reproducible identifiers: three
CI builds of identical source produced three different artifact
hashes (T320: `c49ba3c0…`, `7bf15359…`, `ebd0af0a…`) because xclbin
embeds build metadata. Verdicts, sizes and layer/segment/weight counts
were identical across builds. The build actually run on hardware must
be hashed and recorded at run time; a hash from this table cannot be
used to identify it.

## Hardware mission (D) — stopped before the first device write

Device inventory on this host (LXC guest `xdna-worker`, up since
2026-12-11 05:22:29):

    PCI     c3:00.1  1022:17f0 rev 11  subsystem f111:000a
    driver  amdxdna, srcversion 4612EC552523E4C8FB4B5E5
    FW      1.1.2.65  (vbnv RyzenAI-npu5)
    node    /dev/accel/accel0 (char 261:0, 660 root:root)
    xrt-smi (pinned image)  one device [0000:c3:00.1] RyzenAI-npu5, 8 columns

The XDNA2 device is present and visible in the container: the
read-only `xrt-smi examine` succeeded. There is no access blocker for
the device. `1022:1502` is not involved.

Two host preconditions failed, so no xclbin was registered, no
hardware context was created by this mission and no inference ran:

1. **Unrecorded stack.** The host reports BIOS **03.06** (INSYDE,
   07/13/2026). Every compatibility row and the bring-up
   precondition specify 03.05. Running here would be an observation on
   a stack with no prior data, newer than the O-003 machine (03.05)
   that hard-reset. I did not change the BIOS and cannot.
2. **Unidentified live NPU contexts.** The device report lists six
   hardware contexts under host PIDs 1389594 (ctx 1, 168,221
   submissions) and 1443991 (ctx 1–5, 0 submissions). Neither PID is
   in this container's PID namespace, so `fuser` or a `/proc` scan
   here cannot identify them. Note for every earlier "NPU free"
   check from this sandbox: `fuser` only ever proved no
   container-local holder. This mission would register an AIE2P
   xclbin and create a new context beside those six with
   never-run-on-hardware code; the platform's documented failure mode
   under NPU load with a concurrent workload is a host reset (O-003),
   whose blast radius cannot be assessed from here.

Monitoring limits observed from the sandbox: host `dmesg` and debugfs
are not visible, and the NPU function exposes no AER counters. The
available surfaces are the XRT device report (HW context table, Err
column), runtime PM state and device responsiveness. "MC28" could not
be mapped to any surface visible here and must be read on the host.

Evidence: `/mnt/downloads/fxdna-open02a/evidence/` —
`00-xrt-smi-baseline.log`, `00-BLOCKERS.md` (with the unblock
procedure), `run.sh` (the container invocation to use once cleared).

### To unblock (on the Proxmox host)

1. `ps -o pid,etimes,cmd -p 1389594,1443991` — identify the context
   owners and decide whether they are a production/soak worker. If
   they are retired leftovers, the owner retires them; this mission
   will not stop them.
2. Confirm the BIOS 03.06 change was intended and whether it becomes
   a new compatibility observation row (it must not be folded into
   the 03.05 rows).
3. Re-run the read-only baseline; proceed only when the context table
   has no unexplained contexts, or the known owner has acknowledged
   coexistence.

### Sequence once unblocked (escalate only on a clean pass)

1. `prepare local://yolov9-t-320 --wait` with
   `FXDNA_BACKEND=xdna1 FXDNA_XDNA1_TARGET=npu2` (device-free compile),
   then `validate_offline_artifact.py ARTIFACT npu2`.
2. `npu_head_parity.py ARTIFACT yolov9-t-320.onnx out.npz`: T320
   activation (both gates), one inference, ORT comparison.
3. XRT device report after; any context error, hang or reset is a
   stop condition. Preserve evidence; inhibit; never auto-retry.
4. Only if clean: `stability run --profile smoke`, then `gentle`,
   then C320 (compile, validate, head parity, same escalation).

## Residual debt

Sonar on the reconciled head: 50 findings, 48 in #47's own kernel and
optimizer sources (`unified_gen.py` 24, `hostpass.c` 20, the `.cc`
kernels 3, `test_xdna1_target.py` 2); one in this work's
`npu_head_parity.py` (complexity, fixed by extracting the per-head
comparison). Tracked in issue #53. Not part of the hardware gate.

## Disposition

PR #47 and the stacked PR #54 remain unmerged; the XDNA2 backend on
the open toolchain is experimental and not production. Completion
requires the hardware stage above to run and pass on the physical
`1022:17f0` device.
