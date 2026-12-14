# XDNA1 OPEN-02 qualification — physical-device gate

Status: **gates passed on this host (CPU-only); XDNA1 hardware bring-up
pending.** PR #47 and the XDNA1 backend remain unmerged /
non-production until this report has been reviewed and the hardware
steps have been run on a real 1022:1502 part.

## Scope and findings

OPEN-02 confirmed three facts about PR #47 (`75ba932`):

1. `compiler/xdna1.py:detect_target()` returned the explicit target
   override before ever looking at the physical PCI device.
2. `backends/xdna1/npu_pipeline.py` opened `pyxrt.device(0)` and
   registered the xclbin with no check that the physical device
   matches the artifact target.
3. Supervisor tests covered artifact-versus-config compatibility,
   never artifact-versus-physical-device compatibility.

## Gate design (this branch: `xdna1-open02-gate`)

Offline compilation and runtime serving are now two separate things:

- **Offline target selection** (`detect_target`) is unchanged in
  behaviour and stays device-free: `FXDNA_XDNA1_TARGET=npu2` (explicit
  opt-in) or the visible PCI decide what to BUILD for. Its docstring
  now states it is never proof of what will serve the artifact.
- **Runtime hardware gate** (`backends/xdna1/hardware.check_ready`)
  runs before anything device-shaped:
  - activation side: `Xdna1Backend.spawn_worker` refuses (raises
    `WorkerError("WORKER_SPAWN")` → existing inhibit policy, never an
    auto-retry) unless the physical device agrees with the configured
    target;
  - worker side: `NpuPipeline.__init__` re-checks independently before
    importing pyxrt, opening the device, registering the xclbin or
    creating a hardware context.
- Agreement means all of: exactly one accelerator device present
  (ambiguity is refused, never resolved to XRT device 0), it is the
  configured device, its PCI id is readable, is supported, and equals
  the artifact target's PCI:
  - `npu` (XDNA1) → `1022:1502`
  - `npu2` (XDNA2) → `1022:17f0` — serving additionally requires the
    explicit opt-in (`FXDNA_XDNA1_TARGET=npu2`) at runtime; the
    artifact alone never flips it on.
- Artifacts are self-describing: `make_artifact` records `target` in
  the manifest; the worker refuses an artifact without a known target
  (recompile required) — fail closed for pre-gate artifacts.
- The worker receives the configured device and selected target via
  `NativeWorker.spawn(..., extra_env=...)`; the vendor path passes no
  extra env and its behaviour is unchanged.
- Device-free cross-compilation of both targets is preserved and
  pinned by tests.

## Regression tests (tests/unit/test_xdna1_hardware_gate.py)

All negative cases use mocked sysfs trees and a recording pyxrt fake;
no incompatible binary is ever registered against real hardware.

| Required case | Test |
|---|---|
| Offline XDNA1 and XDNA2 compilation permitted | `OfflineCompilationTest` (no device → npu; opt-in → npu2; profiles accept both) |
| XDNA1 artifact on XDNA1 accepted | `HardwareGateTest.test_xdna1_device_accepts_npu_target` |
| XDNA2 artifact on XDNA2 accepted with explicit opt-in | `test_xdna2_device_accepts_npu2_target` + runtime opt-in check in `from_artifact` |
| Both cross-generation mismatches refused | `test_cross_generation_mismatches_refused` (MISMATCHED) |
| Missing and unknown physical devices refused at activation | `test_missing_device_refused` (MISSING), `test_unknown_pci_refused` (UNSUPPORTED), `test_unidentifiable_device_refused` (UNIDENTIFIABLE) |
| Configured accelerator vs selected XRT device mismatch refused | `test_configured_device_not_present_refused`, `test_ambiguous_devices_refused` (AMBIGUOUS — device 0 never guessed) |
| Rejected cases make zero xclbin-registration / hw-context calls | `PipelineGateTest.test_rejected_cases_make_zero_hardware_calls` — recording fake asserts an empty call list for all six refusal classes |
| Vendor backend behaviour unchanged | `extra_env` defaults to none on `NativeWorker.spawn`; vendor suites green; `test_vendor_image_scope` unchanged |

## What ran on this host (no NPU operations)

- Full suites on the gated branch: 622+ unit / 17 contract / 55
  integration green; ruff clean.
- 13 new hardware-gate tests green (incl. zero-call assertions).
- **Offline T320 compile evidence (CI job, device-free)**: compiled
  inside the built XDNA1 image with the pinned toolchain —
  PLANNED 185 layers / 10 segments; DONE wall 17.7 s;
  source `338ba4ad…`; xclbin `f97280ec…` (metadata diff 68 B);
  artifact `5edae74b7642098854d8ee40dfa5aed80db9daacd344edb1b81c17a
  9d7c03b53` (8,007,680 B). Stream validation:
  `tools/xdna1/check_stream.py` — 0 problems on every segment;
  artifact re-open asserts `target == npu` and passes the planner
  invariants. Compile log + artifact hash attached to the CI run.
- Sonar exact-head: the OPEN-02 gate code adds zero findings. The
  20 findings Sonar reports on this PR are #47's own new code
  (fxdna_worker_xdna1.py complexity 106, hostpass.c nesting/complexity)
  — tracked in issue #53, together with CodeRabbit's functional
  findings on #47's dataflow/kernel code (A-walk chunk limit, grouped-B
  shim dimension limit, stream admission logic, head-tensor capture
  path for ORT comparison). **These are part of the #47 merge
  checklist.**

## Gate fixes applied during qualification (CodeRabbit)

- HardwareRefused at spawn is converted to the WorkerError contract
  (WORKER_SPAWN) so activation refusal inhibits instead of crashing.
- The pyxrt binding is stored on the pipeline instance again (later
  dispatch methods use it).
- The offline-compile CI job fetches the evidence model from the
  publishing repository, propagates the compiler exit through `tee`,
  and writes scratch into world-writable dirs for the uid-10001
  container.

## What remains (requires a physical 1022:1502 part)

Procedure for the hardware bring-up, in order, with the corrected
alpha.4-or-later XRT/firmware lineage on the host (never alpha.2/3):

1. `packaging/xdna1/check_env.sh` all-green on the target host.
2. Pull the pinned experimental image (dispatch `push_xdna1_image`
   on this branch; digest recorded in the run summary) — pull by
   digest, never by tag.
3. Isolated T320: `prepare` (offline compile, device-free) →
   activation (the gate runs here) → ONE inference.
4. ORT comparison of head tensors (tools/xdna1/ort_parity.py
   methodology) on the NPU result.
5. Memory-controller error monitoring throughout: poll the XRT
   error/ECC counters (`xrt-smi examine -r error` equivalent for the
   XDNA1 lineage) before, during and after; ANY non-zero counter
   event or unexpected reset is a stop condition.
6. Only if all clean: `stability run --profile smoke`, then
   `--profile gentle`, then C320 (same escalation).
7. Existing host isolation rules apply throughout: no other NPU
   client, evidence captured to the host-backed workspace, stop on
   any device fault / non-finite output / host anomaly, preserve
   evidence, inhibit, never auto-retry.

## Disposition

- PR #47 is NOT merged. The gate lives on `xdna1-open02-gate`
  (pr-47 head + the changes above) so the contributor can adopt it
  into #47 or rebase; the merge decision happens after this report
  is reviewed and the hardware steps have produced a clean run.
- The XDNA1 backend is not production and must not be promoted from
  this branch.
