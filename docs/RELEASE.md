# Release process (Task 8.5)

One automated path from approved source to GHCR — no manual image
handling, no self-hosted runners. The owner merges to `main`, then
pushes a version tag; the `Release` workflow runs on pinned
`ubuntu-24.04` stock runners and does everything else, including
creating the GitHub Release with SBOM + manifest. There is exactly
one publication trigger (a pushed `v*` tag), so a version builds
exactly once. Manual dispatch is dry-run only by construction and
can never publish.

CI coverage of the two images: `build.yml` builds the XDNA1 appliance
(`packaging/xdna1/Dockerfile`) on every PR and push to
`main`, without pushing it. The XDNA2 appliance needs the private vendor
payload and is therefore built only by this workflow (a `workflow_dispatch`
dry-run is the pre-tag check); there is no PR-time XDNA2 image build.
Publishing an XDNA1 image is not part of this process and would need a
separate distribution-scope review.

## XDNA1 appliance release dry run (OPEN-07)

The `xdna1-image` job in `build.yml` runs `tools/xdna1/release_dry_run.py`
on the hosted `ubuntu-24.04` runner for every PR and push to `main`, with
no secrets, registry permissions or publication. It builds
`linux/amd64` once, verifies the exact local image by ID, and checks that
both Ubuntu 26.04 stages are pinned by verified digest, the builder
dependencies are hash-pinned (`packaging/xdna1/requirements-build.txt`),
and the existing hash-pinned serve and compile environments are unchanged.
The rehearsal version is `0.0.0-rc.0`; the full checked-out revision is
baked into `/opt/fxdna/build-identity.json` and the OCI source, revision,
version and created labels. A PR test merge revision is recorded
separately from the PR branch head (`checkout_kind`, `source_sha`,
`branch_head_sha`, `pr_head_sha`, `pr_test_merge_sha`).

The job uses the image's default `10001:10001` user with no device, no
network, no mounted source tree and disposable writable scratch. It checks
`--help`, passive `doctor`, the unavailable `health --ready` response
without a daemon, the executable worker and root-owned packaged library,
worker imports, the isolated compile environment without ORT, and
`compile_model --identity`. It then generates a tiny deterministic
supported ONNX graph in scratch, runs one real CPU-only compile for target
`npu`, checks every segment with `tools/xdna1/check_stream.py`, and reads
back the new `.rai` to verify target, source hash and segment set.

The uploaded `xdna1-dry-run-records` artifact contains the release
manifest, CycloneDX 1.5 SBOM (OS packages and both Python environments,
validated with `tools/validate_sbom.py`), apt/Python inventories,
requirements reconciliation, XDNA1 component map, applicable notices,
checksums, and sanity/compile summaries. The manifest records
`local_image_id`, `image_digest: null` and `published: false`. Models,
compiled artifacts, images and raw work directories are never uploaded.
Negative tests in the job prove mismatched identity and missing required
components fail the gate.

Supported scope: hardware-free image build, identity, SBOM and CPU-only
compile rehearsal. Not covered: NPU runtime or inference, hardware
qualification, model sweeps, registry publication, tags, releases,
attestations, or byte reproducibility (apt packages float within the
pinned base digest and the build timestamp is recorded). Remaining
approval steps: review the records, SBOM and component map; complete
distribution/licence review for Ubuntu packages and Python wheels;
approve any future XDNA1 publication path; and qualify the actual
candidate by image digest on XDNA1 hardware in a separate approved step.

The audited vendor payload is not in the repo and never enters CI
artifacts: it ships as a content-pinned tarball in a PRIVATE Backblaze
B2 bucket (`packaging/vendor-bundle.json` records bucket, bundle name
and sha256 — no secrets). The job downloads it by the exact filename
derived from the in-tree manifest, verifies its sha256 against the
committed receipt, extracts it, and verifies every file with
`verify_payload` plus a `vendor.lock.json` consistency check before
building. Staged input is deleted in an `always()` cleanup step.

## One-time owner setup (all required before first use)

1. **Backblaze B2.** Keep `B2_APP_KEY` (a secret of the `release`
   environment, so it is only exposed after the approval gate) and
   `B2_KEY_ID` (repository variable) set. The key is restricted to
   the private vendor bucket; it can only read the pinned bundle.
2. **Environment.** Create the `release` environment with required
   owner approval. The build/publish/attest job runs under it; the
   GitHub-Release job deliberately does not (it consumes no B2
   credential, and the publication gate is already crossed), so there
   is exactly one approval pause per release.
3. Nothing else: stock runners provide `docker`, `python3`, `git`
   and `gh`. No `/dev/accel` needed (release building is
   hardware-free), no self-hosted runner to maintain.

## Cutting a release

- **Release candidate:** `git push` tag `v0.1.0-rc.2` — only a
  pushed `v*` tag publishes. Publishes `:0.1.0-rc.2` and
  `:sha-<short>` only — never `:latest`.
- **Stable:** `git push` tag `v0.1.0` — only a pushed `v*` tag
  publishes. Publishes `:0.1.0`, `:0.1`, `:0`, `:latest` and
  `:sha-<short>` — all tags resolve to one digest (asserted in the
  job; divergence fails).
- **Dry run** (recommended first): Actions → Release → Run workflow
  (optionally with a `version_tag`). Builds, generates SBOM/manifest
  and runs the image sanity gate against the local image, then
  uploads the SBOM, release manifest and package inventory as the
  `release-records` workflow artifact. Pushes, attests and creates
  nothing: no image push, no attestations, no GitHub Release (each
  job runs on a fresh runner with no shared image store, so
  cross-job validation only applies to pushed digests). Dispatch can
  never publish, so the requested version cannot diverge from the
  built SHA.
- **First publish visibility.** GHCR packages publish private by
  default. The package already exists from the failed `v0.1.0-rc.1`
  attempt (pushed image, no usable release). After `v0.1.0-rc.2`
  completes, handle/remove the failed rc.1 package version first,
  then switch the `frigate-xdna` package to Public in its settings
  before the anonymous-pull smoke — otherwise the pull check fails
  on authorisation rather than proving public availability.
- **Pinned inputs.** The base image is digest-pinned
  (digest-only `ubuntu@sha256:008173c2…`, i.e. docker.io 24.04;
  bump deliberately with a fresh `base-packages.txt` inventory,
  which the workflow records per release). Build-tool versions are pinned in `packaging/Dockerfile`
  (`pip`/`setuptools`/`wheel`); runtime/test pins live in
  `requirements.lock` and `packaging/constraints-*.txt`. No floating
  `--upgrade` remains on the release path.

## What the workflow proves per release

- Exact tag SHA checked out (dirty tree refuses).
- Vendor payload byte-identical to the audited manifest; lock
  consistent; versions never regenerated in the job.
- `linux/amd64` build from `packaging/Dockerfile` + exact source tree
  with OCI labels (source/revision/version/created; licences name the
  split between MIT project code and AMD-EULA/third-party terms).
  The same tag version + source SHA are baked into
  `/opt/fxdna/build-identity.json` (`FXDNA_VERSION`/`FXDNA_REVISION`
  build args); startup output, status, and `fxdna --version` report
  that baked identity, never a mutable image tag. The sanity gate
  compares the reported identity with the expected version/revision
  pre-push and post-push, and refuses an image that reports a
  development build.
- CycloneDX SBOM + release manifest (source SHA, image digest, vendor
  manifest digest, recipe ID, base image) regenerated from release
  inputs — never the checked-in 8.4 report. Published manifests
carry the GHCR `image_digest`; dry-run manifests carry `null` plus
the `local_image_id` instead.
- OIDC build-provenance + SBOM attestations on the pushed digest.
- Post-push pull-by-digest into a clean environment: image starts,
  `fxdna --help`/`health`, legal notices present, native worker
  present with no forbidden linkage, no `.onnx`/`.rai`/credentials,
  in-image vendor manifest matches the release record.
- SBOM + manifest attached to the GitHub Release (release events);
  workflow artifacts otherwise. Vendor payload, models and keys never
  leave the builder.

## Compatibility (conservative)

Certified: Ryzen AI Max 300 / Strix Halo — the tested platform as
recorded in `docs/RELEASE-8.4.md`. Other XDNA2 platforms: not yet
certified. `latest` is only ever published for stable releases.
