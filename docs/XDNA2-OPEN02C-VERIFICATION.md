# XDNA2 (npu2) — OPEN-02C final offline verification

Status: **offline verification passed; frozen runtime preserved; hardware on
HOLD.** No merge, no production change, no kernel/compiler/runtime change.

The frozen revision stays `xdna1-open02a` @ `1b5a498` and its image
`ghcr.io/mitchins/frigate-xdna@sha256:e7bd9b42b2c81caa0c26bb2fb52ab1bf9feaf6f79313973904668f479aa8a420`.
Everything in this note lives on the tooling branch `tools/open02c`, on top
of the frozen head, and touches only `tools/`, `tests/`, `requirements.lock`
and this document — `src/` and `packaging/` are byte-identical to `1b5a498`
(so the pinned image is unchanged and was not rebuilt).

## 1. Contributor head

PR #47 fetched at `096a1baf155230a7b322c841c5bb835021e38d52` (the branch was
re-based again with new commit SHAs; the tree delta from `4498503` is what
matters).

Verified: `git diff 4498503 096a1ba` changes exactly two files —

    tools/xdna1/check_stream.py
    tests/unit/test_xdna1_check_stream.py

Those two files are taken verbatim from `096a1ba` (byte-identical hashes
below). Nothing else on the branch changed.

## 2. Updated checker against the frozen compilation work directories

The new checker adds DMA **completion-proof** checking: a freed non-token
task must have its completion causally proven through an awaited token
before its channel's descriptors may be reused. Its own tests include the
positive and negative cases for this (`test_reuse_after_dma_free_before_completion_proof_fails`,
`test_dma_free_then_proof_then_reuse_passes`): 15 tests, all pass.

Run in the **pinned runtime image** (by digest, above), against the frozen
T320 and C320 work directories produced by that image, with the exact ONNX
exports (no device):

| | T320 | C320 |
|---|---|---|
| model SHA-256 | `338ba4addc585da4d19ca59624cc51d9ff8aa8ef1e7675b5b5f9e456fa5ea4ce` | `c7009a1cf132aa2659214b9143f9d5d580da3e95e82b9b39baaa94d7d385c3d4` |
| artifact SHA-256 | `77fb2384f9485ac9974699d415073448d512a4a1806b4b9aee5b980f598f441e` | `f69f2d9fa4788097b772dfec2eabd90e7418ad4c63e441de545b894c89d4fa17` |
| streams manifest digest* | `bc80aa4d43769bb92c8677ac17661b5351444c11a720ea6c8c38c6f3efba010a` | `05ac7ae1c67cf9cf6ab36ef4248dcbad7732c25aa87ab26271eec17c9907913b` |
| segments passing | **10 / 10**, 0 problems | **15 / 15**, 0 problems |
| checker exit | 0 | 0 |
| checker log SHA-256 | `fa9477bec6c08b842803dc63ea3aeb23ca2fe81b297e93053c5a41c6b5d215a4` | `5ceb94c244810e4b843c287e4d7d7df9c6ec96f376e3f8f8eafddfa2e261dddc` |

\* `sha256sum streams/*.bin | sort -k2 | sha256sum` over the work directory.

Every segment of both models passes the DMA completion-proof checks. No
genuine failure was found.

## 3. Checker revision

| file | SHA-256 (identical to #47 `096a1ba`) |
|---|---|
| `tools/xdna1/check_stream.py` | `0736a8f0e28a033f5c7ecc672b77546df461afdb69c99b356ae673542183d0f4` |
| `tests/unit/test_xdna1_check_stream.py` | `2a200dbc1371cc139f362fb31088a7c7539e600d94dd7e8e8ca3aa072984b2c8` |

## 4. Standalone parity harness (`tools/xdna1/npu_head_parity.py`)

Corrected:

- **Source identity enforced.** The source ONNX file's SHA-256 must equal
  the artifact manifest's `source_sha256`; a mismatch or an absent manifest
  hash is refused (exit 2) **before any hardware is touched**.
- **Input shape validated.** The source model must have exactly one
  non-initializer graph input of concrete float32 `[1, 3, H, W]` with
  `H == W`, and `H` must equal the artifact plan's `input_size`.
- **Preconditions before activation.** The expected heads are read from the
  artifact's own `head.onnx` and the ORT reference is produced before
  `from_artifact` opens the device; a reference failure never reaches
  hardware. The live head session is then checked against the declared
  heads.
- **Exit codes match the documented contract.** 2 = nothing compared
  (arguments, missing package, unreadable artifact/model, hash mismatch,
  invalid/mismatched input shape, opt-in mismatch, hardware gate refusal,
  activation failure, ORT failure, unwritable evidence); 1 = the comparison
  ran and failed (missing/non-finite/over-bound/undeclared head, NPU
  inference raising, head declares nothing, hostpass not packaged);
  0 = PASS. No tracebacks.

Verified offline in the pinned image against the real frozen artifacts and
exports (no device passed through):

- T artifact + T model: preconditions pass, then the hardware gate refuses
  `MISSING` (exit 2) — device node not passed through.
- T artifact + C model, and C artifact + T model: hash mismatch, exit 2,
  refused before the gate.
- Opt-in unset: exit 2.

Tests: `tests/unit/test_xdna1_head_parity.py` now has **27** tests (the
original 11 + 16 new for the preconditions, shape validation and exit
codes). To make them execute in CI instead of skipping, `requirements.lock`
(dev/test section only) pins `onnxruntime==1.32.0` with its `flatbuffers`
and `packaging` closure (already-pinned numpy/protobuf shared). Verified in
a clean Python 3.12 venv installed from `requirements.lock`: 27 tests run,
0 skipped, all pass.

Tooling hashes at this revision (HEAD of `tools/open02c`):

| file | SHA-256 |
|---|---|
| `tools/xdna1/npu_head_parity.py` | `cde43a69fa36ccf7962ff291ae5888ed18683ccf0670cfee57871a492b2108db` |
| `tests/unit/test_xdna1_head_parity.py` | `376b72f4b2e1e3899ce3356dad65a74c1f86de313e1c30f4b886262036f6d245` |
| `requirements.lock` | `5e36da07b0b8fc4e2145748ccdbddbdfba82c2614ba2547888c3e889e2b4cc58` |

## 5. Suites on this tooling branch

730 unit / 17 contract / 55 integration tests green (30 unit skips are the
27 parity tests in the ORT-less dev venv plus the existing gcc/model-gated
ones); ruff clean. On the frozen branch the image and `src/` are unchanged.

## 6. Hardware

Remains on **HOLD**, unchanged from OPEN-02B: host-side identification and
clearance of the live NPU contexts (host PIDs 1389594, 1443991) and host
monitoring. No device operation was performed for OPEN-02C (only device-free
container runs in the pinned image). No merges.
