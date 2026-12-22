#!/usr/bin/env python3
"""XDNA1 release-candidate guard/publish/validate/rehearsal entry point (OPEN-08).

Publishing is disabled by default. The approved workflow_dispatch path requires
an unused X.Y.Z-rc.N version, exact reviewed main SHA, green CI/Sonar, an explicit
maintainer approval token, the protected ``xdna1-candidate`` environment and the
repository variable ``XDNA1_CANDIDATE_PUBLISH_ENABLED=true``. Rehearsal mode
only writes to a disposable loopback registry and keeps image_digest null and
published false.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import release_dry_run as dry

REPO = dry.REPO
CANDIDATE_OUT = REPO / "candidate-out"
REHEARSAL_OUT = REPO / "candidate-rehearsal-out"
CANDIDATE_REGISTRY = "ghcr.io/mitchins/frigate-xdna-xdna1"
REHEARSAL_VERSION = "0.0.0-rc.0"
APPROVAL_TOKEN = "I_APPROVE_XDNA1_CANDIDATE"
PUBLISH_ENABLED_VAR = "XDNA1_CANDIDATE_PUBLISH_ENABLED"
ENVIRONMENT_NAME = "xdna1-candidate"
SONAR_PROJECT = "mitchins_frigate-xdna"
GITHUB_API = "https://api.github.com"
SONAR_API = "https://sonarcloud.io"
MAIN_REF = "refs/heads/main"
REHEARSAL_REGISTRY_RE = re.compile(
    r"^(?:127\.0\.0\.1|localhost):\d{1,5}/mitchins/frigate-xdna-xdna1$"
)
RC_VERSION_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)-rc\.(0|[1-9]\d*)$"
)
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
REQUIRED_CHECKS = (
    "Hardware-free tests + coverage + lint",
    "XDNA1 appliance image build (no push)",
    "XDNA1 candidate handoff rehearsal (loopback registry)",
    "SonarQube",
)
ALLOWED_CHECK_CONCLUSIONS = frozenset({"success", "skipped", "neutral"})
CANDIDATE_WORKFLOW_CHECKS = frozenset({
    "Validate candidate inputs, CI and Sonar (read-only)",
    "Build once, verify and push approved XDNA1 candidate",
    "Pull candidate by digest and qualify (fresh runner)",
})
NON_REHEARSAL_PROBE_VERSION = "0.1.0-rc.1"
MANIFEST_FILE = "release-manifest.json"
RECEIPT_FILE = "registry-receipt.json"
GUARD_FILE = "candidate-guard.json"
QUALIFICATION_FILE = "candidate-qualification.json"
REHEARSAL_FILE = "candidate-rehearsal-summary.json"
CHECKSUMS_FILE = "checksums.sha256"


class CandidateError(RuntimeError):
    """A candidate guard, publication or validation check failed."""


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json(path: Path, payload) -> None:
    dry.write_json(path, payload)


def append_github_output(values: dict) -> None:
    target = os.environ.get("GITHUB_OUTPUT")
    if not target:
        return
    with open(target, "a", encoding="utf-8") as handle:
        for key, value in values.items():
            handle.write(f"{key}={value}\n")


def validate_version(version: str) -> str:
    value = (version or "").strip()
    match = RC_VERSION_RE.fullmatch(value)
    if not match:
        raise CandidateError(
            f"version must be X.Y.Z-rc.N (no latest/stable aliases): {version!r}"
        )
    numbers = [int(match.group(index)) for index in (1, 2, 3)]
    if numbers == [0, 0, 0]:
        raise CandidateError(
            "rehearsal versions 0.0.0-rc.* are reserved for dry runs"
        )
    return value


def validate_source_sha(source_sha: str) -> str:
    value = (source_sha or "").strip()
    if not re.fullmatch(dry.REVISION_RE, value):
        raise CandidateError(f"source_sha must be a full 40-hex SHA: {source_sha!r}")
    return value


def validate_digest(digest: str) -> str:
    value = (digest or "").strip()
    if not DIGEST_RE.fullmatch(value):
        raise CandidateError(f"malformed registry manifest digest: {digest!r}")
    return value


def validate_rehearsal_registry(registry: str) -> str:
    value = (registry or "").strip()
    if not REHEARSAL_REGISTRY_RE.fullmatch(value):
        raise CandidateError(
            "rehearsal mode only permits a loopback registry under "
            f"/mitchins/frigate-xdna-xdna1: {registry!r}"
        )
    return value


def validate_publish_registry(registry: str) -> str:
    value = (registry or "").strip()
    if value != CANDIDATE_REGISTRY:
        raise CandidateError(
            f"candidate publication is limited to {CANDIDATE_REGISTRY}: {registry!r}"
        )
    return value


def validate_candidate_request(*, version: str, source_sha: str,
                               approval: str, publish_requested,
                               publish_enabled: str, git_ref: str,
                               github_sha: str, head_sha: str,
                               main_sha: str) -> dict:
    version = validate_version(version)
    source_sha = validate_source_sha(source_sha)
    if str(publish_requested).lower() != "true":
        raise CandidateError(
            "publishing is disabled by default; dispatch with publish=true"
        )
    if str(publish_enabled).lower() != "true":
        raise CandidateError(
            f"repository variable {PUBLISH_ENABLED_VAR} is not true"
        )
    if approval != APPROVAL_TOKEN:
        raise CandidateError("missing or invalid maintainer approval token")
    if git_ref != MAIN_REF:
        raise CandidateError(
            f"candidate dispatch must run on {MAIN_REF}, got {git_ref!r}"
        )
    if github_sha != source_sha:
        raise CandidateError(
            "source_sha does not match the dispatched checkout (stale revision)"
        )
    if head_sha != source_sha:
        raise CandidateError(
            "checked-out HEAD does not match source_sha (stale revision)"
        )
    if main_sha != source_sha:
        raise CandidateError(
            "source_sha is not the current main commit (stale revision)"
        )
    return {
        "version": version,
        "source_sha": source_sha,
        "git_ref": git_ref,
    }


def http_get_json(url: str, *, token: str | None = None,
                  basic_auth: str | None = None) -> dict:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "fxdna-xdna1-candidate",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if basic_auth:
        encoded = base64.b64encode((basic_auth + ":").encode()).decode()
        headers["Authorization"] = f"Basic {encoded}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except Exception as exc:  # noqa: BLE001
        raise CandidateError(f"API request failed for {url}: {exc}") from exc


def _check_github_checks(source_sha: str, repo: str, token: str,
                         getter) -> list[dict]:
    if not token:
        raise CandidateError("GITHUB_TOKEN is required to verify CI")
    url = (
        f"{GITHUB_API}/repos/{repo}/commits/{source_sha}/check-runs"
        "?per_page=100&filter=latest"
    )
    data = getter(url, token=token)
    runs = [
        run for run in data.get("check_runs", [])
        if run.get("name") not in CANDIDATE_WORKFLOW_CHECKS
    ]
    by_name = {run.get("name"): run for run in runs}
    errors = []
    for name in REQUIRED_CHECKS:
        run = by_name.get(name)
        if run is None:
            errors.append(f"missing check run: {name}")
        elif run.get("status") != "completed" or run.get(
            "conclusion"
        ) != "success":
            errors.append(
                f"required check not green: {name} "
                f"({run.get('status')}/{run.get('conclusion')})"
            )
    for run in runs:
        if run.get("status") != "completed":
            errors.append(
                f"check incomplete: {run.get('name')} ({run.get('status')})"
            )
        elif run.get("conclusion") not in ALLOWED_CHECK_CONCLUSIONS:
            errors.append(
                f"check not green: {run.get('name')} ({run.get('conclusion')})"
            )
    if errors:
        raise CandidateError("CI gate failed: " + "; ".join(errors))
    return [
        {"name": run.get("name"), "conclusion": run.get("conclusion")}
        for run in sorted(runs, key=lambda item: item.get("name") or "")
    ]


def _check_sonar_main(source_sha: str, sonar_token: str, getter) -> dict:
    if not sonar_token:
        raise CandidateError("SONAR_TOKEN is required to verify SonarCloud")
    status_url = (
        f"{SONAR_API}/api/qualitygates/project_status"
        f"?projectKey={SONAR_PROJECT}&branch=main"
    )
    gate = getter(status_url, basic_auth=sonar_token)
    gate_status = (gate.get("projectStatus") or {}).get("status")
    if gate_status != "OK":
        raise CandidateError(f"SonarCloud main gate is not OK: {gate_status!r}")
    analyses_url = (
        f"{SONAR_API}/api/project_analyses/search"
        f"?project={SONAR_PROJECT}&branch=main&ps=1"
    )
    analyses = getter(analyses_url, basic_auth=sonar_token)
    latest = (analyses.get("analyses") or [{}])[0]
    if latest.get("revision") != source_sha:
        raise CandidateError(
            "latest SonarCloud main analysis revision does not match source_sha: "
            f"{latest.get('revision')!r}"
        )
    return {
        "gate": "OK",
        "revision": latest.get("revision"),
        "date": latest.get("date"),
    }


def check_source_gates(source_sha: str, repo: str, github_token: str,
                       sonar_token: str, getter=http_get_json) -> dict:
    source_sha = validate_source_sha(source_sha)
    checks = _check_github_checks(source_sha, repo, github_token, getter)
    sonar = _check_sonar_main(source_sha, sonar_token, getter)
    return {"checks": checks, "sonar": sonar}


def check_git_tag_unused(version: str, repo: str, token: str,
                         getter=http_get_json) -> None:
    if not token:
        raise CandidateError("GITHUB_TOKEN is required to check existing tags")
    for candidate in (f"v{version}", version):
        url = (
            f"{GITHUB_API}/repos/{repo}/git/matching-refs/tags/{candidate}"
        )
        refs = getter(url, token=token)
        exact = f"refs/tags/{candidate}"
        if any(item.get("ref") == exact for item in refs):
            raise CandidateError(f"git tag already exists: {candidate}")


def check_registry_tag_unused(registry: str, version: str, *,
                              docker_runner=dry.docker) -> None:
    reference = f"{registry}:{version}"
    args = ["manifest", "inspect"]
    if REHEARSAL_REGISTRY_RE.fullmatch(registry):
        args.append("--insecure")
    proc = docker_runner([*args, reference], check=False)
    if proc.returncode == 0:
        raise CandidateError(f"candidate registry tag already exists: {reference}")
    text = ((proc.stdout or "") + (proc.stderr or "")).lower()
    markers = (
        "no such manifest", "manifest unknown", "not found", "name unknown",
        "404",
    )
    if any(marker in text for marker in markers):
        return
    raise CandidateError(
        f"could not confirm candidate tag {reference} is unused: "
        f"{(proc.stderr or proc.stdout)[-300:]}"
    )


def _current_main_sha(repo: str, token: str, getter) -> str:
    data = getter(
        f"{GITHUB_API}/repos/{repo}/git/ref/heads/main", token=token
    )
    sha = (data.get("object") or {}).get("sha")
    if not isinstance(sha, str) or not re.fullmatch(dry.REVISION_RE, sha):
        raise CandidateError(f"cannot resolve current main SHA: {sha!r}")
    return sha


def _git_clean_head(expected_sha: str) -> str:
    if dry.git_value("status", "--porcelain"):
        raise CandidateError("refusing candidate operation from a dirty checkout")
    head = dry.git_value("rev-parse", "HEAD")
    if head != expected_sha:
        raise CandidateError(
            f"checked-out HEAD {head} does not match source_sha {expected_sha}"
        )
    return head


def _candidate_meta(revision: str) -> dict:
    return {
        "source_sha": revision,
        "source_tree": dry.git_value("rev-parse", "HEAD^{tree}"),
        "checkout_kind": "candidate_main",
        "branch_head_sha": revision,
        "pr_head_sha": None,
        "pr_base_sha": None,
        "pr_test_merge_sha": None,
    }


def run_guard() -> dict:
    version = os.environ.get("XDNA1_CANDIDATE_VERSION", "")
    source_sha = os.environ.get("XDNA1_CANDIDATE_SOURCE_SHA", "")
    approval = os.environ.get("XDNA1_CANDIDATE_APPROVAL", "")
    publish_requested = os.environ.get("XDNA1_CANDIDATE_PUBLISH", "false")
    publish_enabled = os.environ.get(PUBLISH_ENABLED_VAR, "")
    git_ref = os.environ.get("GITHUB_REF", "")
    github_sha = os.environ.get("GITHUB_SHA", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "mitchins/frigate-xdna")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    sonar_token = os.environ.get("SONAR_TOKEN", "")
    head_sha = _git_clean_head(validate_source_sha(source_sha))
    main_sha = _current_main_sha(repo, token, http_get_json)
    request = validate_candidate_request(
        version=version, source_sha=source_sha, approval=approval,
        publish_requested=publish_requested, publish_enabled=publish_enabled,
        git_ref=git_ref, github_sha=github_sha, head_sha=head_sha,
        main_sha=main_sha,
    )
    gates = check_source_gates(
        request["source_sha"], repo, token, sonar_token, http_get_json
    )
    check_git_tag_unused(request["version"], repo, token, http_get_json)
    summary = {
        "schema_version": 1,
        "status": "PASS",
        "version": request["version"],
        "source_sha": request["source_sha"],
        "main_sha": main_sha,
        "git_ref": git_ref,
        "ci_checks": gates["checks"],
        "sonar": gates["sonar"],
        "git_tag_unused": True,
        "checks_at": now_utc(),
    }
    if CANDIDATE_OUT.exists():
        shutil.rmtree(CANDIDATE_OUT)
    CANDIDATE_OUT.mkdir(parents=True)
    write_json(CANDIDATE_OUT / GUARD_FILE, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


def _validate_and_prepare_env(require_publish: bool) -> tuple[dict, dict]:
    version = os.environ.get("XDNA1_CANDIDATE_VERSION", "")
    source_sha = os.environ.get("XDNA1_CANDIDATE_SOURCE_SHA", "")
    approval = os.environ.get("XDNA1_CANDIDATE_APPROVAL", "")
    publish_requested = os.environ.get("XDNA1_CANDIDATE_PUBLISH", "false")
    publish_enabled = os.environ.get(PUBLISH_ENABLED_VAR, "")
    git_ref = os.environ.get("GITHUB_REF", "")
    github_sha = os.environ.get("GITHUB_SHA", "")
    repo = os.environ.get("GITHUB_REPOSITORY", "mitchins/frigate-xdna")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
    sonar_token = os.environ.get("SONAR_TOKEN", "")
    registry = (
        os.environ.get("XDNA1_CANDIDATE_REGISTRY", CANDIDATE_REGISTRY)
        if require_publish else CANDIDATE_REGISTRY
    )
    if require_publish:
        registry = validate_publish_registry(registry)
    head_sha = _git_clean_head(validate_source_sha(source_sha))
    main_sha = _current_main_sha(repo, token, http_get_json)
    request = validate_candidate_request(
        version=version, source_sha=source_sha, approval=approval,
        publish_requested=publish_requested, publish_enabled=publish_enabled,
        git_ref=git_ref, github_sha=github_sha, head_sha=head_sha,
        main_sha=main_sha,
    )
    gates = check_source_gates(
        request["source_sha"], repo, token, sonar_token, http_get_json
    )
    check_git_tag_unused(request["version"], repo, token, http_get_json)
    return request, {"gates": gates, "repo": repo, "registry": registry}


def _assert_distribution_ready(result: dict) -> None:
    gate = result["distribution"]["publication_gate"]
    if not gate["available"]:
        raise CandidateError(
            "distribution evidence gate blocks candidate publication: "
            + "; ".join(gate["blocked_reasons"])
        )


def _push_candidate(image_id: str, registry: str, version: str,
                    source_sha: str) -> dict:
    reference = f"{registry}:{version}"
    dry.docker(["tag", image_id, reference])
    proc = dry.docker(["push", reference])
    output = proc.stdout + proc.stderr
    matches = re.findall(r"sha256:[0-9a-f]{64}", output)
    if not matches:
        raise CandidateError("docker push output did not include a manifest digest")
    digest = validate_digest(matches[-1])
    repo_digests = json.loads(
        dry.docker(
            ["image", "inspect", "--format", "{{json .RepoDigests}}", image_id]
        ).stdout
    )
    pinned_ref = f"{registry}@{digest}"
    if pinned_ref not in repo_digests:
        raise CandidateError(
            f"pushed digest {digest} not recorded in image RepoDigests: "
            f"{repo_digests}"
        )
    return {
        "registry": registry,
        "tag": version,
        "version": version,
        "source_sha": source_sha,
        "digest": digest,
        "pull_reference": pinned_ref,
        "local_image_id": image_id,
        "published": True,
        "pushed_at": now_utc(),
    }


def _update_candidate_manifest(out_dir: Path, receipt: dict) -> dict:
    manifest_path = out_dir / MANIFEST_FILE
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("image_digest") is not None or manifest.get("published"):
        raise CandidateError("candidate manifest already has a publication receipt")
    manifest["image_digest"] = receipt["digest"]
    manifest["published"] = True
    manifest["pull_reference"] = receipt["pull_reference"]
    manifest["registry_receipt"] = RECEIPT_FILE
    manifest["registry_receipt_sha256"] = dry.sha256_file(
        out_dir / RECEIPT_FILE
    )
    sanity = json.loads(
        (out_dir / dry.SANITY_SUMMARY_FILE).read_text(encoding="utf-8")
    )
    identity = sanity["identity"]
    dry.validate_identity(
        manifest["version"], manifest["source_sha"], manifest["built_at"],
        identity["labels"], identity["baked"],
        identity["fxdna_version_output"], manifest,
        expected_image_digest=receipt["digest"], expected_published=True,
    )
    write_json(manifest_path, manifest)
    dry.write_checksums(out_dir)
    return manifest


def run_publish() -> dict:
    request, context = _validate_and_prepare_env(require_publish=True)
    version = request["version"]
    revision = request["source_sha"]
    registry = context["registry"]
    created = now_utc()
    local_tag = f"xdna1-candidate:local-{version}"
    check_registry_tag_unused(registry, version)
    print(f"building linux/amd64 {local_tag} at {revision} ({version})...")
    image_id, inspect = dry.build_image(
        version, revision, created, image_tag=local_tag
    )
    result = dry.run_image_checks(
        version=version, image_id=image_id, inspect=inspect,
        meta=_candidate_meta(revision), out_dir=CANDIDATE_OUT,
        release_kind="xdna1-release-candidate", image_ref=f"{registry}:{version}",
        image_digest=None, published=False, created=created,
        extra_manifest={
            "candidate_workflow": ".github/workflows/xdna1-candidate.yml",
            "candidate_environment": ENVIRONMENT_NAME,
            "registry": registry,
            "source_gates": context["gates"],
            "main_sha_verified": revision,
        },
    )
    _assert_distribution_ready(result)
    receipt = _push_candidate(image_id, registry, version, revision)
    write_json(CANDIDATE_OUT / RECEIPT_FILE, receipt)
    manifest = _update_candidate_manifest(CANDIDATE_OUT, receipt)
    append_github_output({
        "digest": receipt["digest"],
        "pull_reference": receipt["pull_reference"],
        "version": version,
    })
    print(json.dumps({
        "status": "PUSHED",
        "version": version,
        "source_sha": revision,
        "local_image_id": image_id,
        "registry_digest": receipt["digest"],
        "pull_reference": receipt["pull_reference"],
        "manifest_digest": manifest["image_digest"],
    }, indent=2, sort_keys=True))
    return receipt


def _require_identity_and_library(image_id: str, manifest: dict,
                                 expected_library_sha: str | None,
                                 expected_launcher_sha: str | None,
                                 expected_digest: str | None,
                                 expected_published: bool,
                                 component_map: dict) -> dict:
    inspect = json.loads(dry.docker(["image", "inspect", image_id]).stdout)[0]
    if inspect.get("Os") != "linux" or inspect.get("Architecture") != "amd64":
        raise CandidateError(
            f"pulled image platform is {inspect.get('Os')}/"
            f"{inspect.get('Architecture')}"
        )
    config = inspect.get("Config") or {}
    if (config.get("User") or "") != "10001:10001":
        raise CandidateError(
            f"pulled image default user is {config.get('User')!r}"
        )
    env_names = dry.check_image_env(config.get("Env") or [])
    labels = config.get("Labels") or {}
    baked = dry.read_baked_identity(image_id)
    version_output = dry.get_version_output(image_id)
    dry.validate_identity(
        manifest["version"], manifest["source_sha"], manifest["built_at"],
        labels, baked, version_output, manifest,
        expected_image_digest=expected_digest,
        expected_published=expected_published,
    )
    components = dry.inspect_components(image_id)
    dry.validate_required_components(components["components"])
    library = components["library"]
    launcher = components["launcher"]
    if library.get("uid") != 0 or library.get("gid") != 0:
        raise CandidateError(f"pulled packaged library is not root-owned: {library}")
    if int(library.get("mode", "0o0"), 8) & 0o022:
        raise CandidateError(f"pulled packaged library has broad write bits: {library}")
    if expected_library_sha and library.get("sha256") != expected_library_sha:
        raise CandidateError("pulled packaged library SHA-256 differs from build")
    if expected_launcher_sha and launcher.get("sha256") != expected_launcher_sha:
        raise CandidateError("pulled worker launcher SHA-256 differs from build")
    legal = dry.check_legal(components, component_map)
    return {
        "image_id": image_id,
        "os": inspect.get("Os"),
        "architecture": inspect.get("Architecture"),
        "default_user": config.get("User"),
        "env_names": env_names,
        "labels": labels,
        "baked": baked,
        "version_output": version_output,
        "library": library,
        "launcher": launcher,
        "legal": legal,
    }


def _verify_pull_reference(registry: str, digest: str,
                           expected_image_id: str) -> tuple[str, str]:
    digest = validate_digest(digest)
    pinned_ref = f"{registry}@{digest}"
    dry.docker(["pull", pinned_ref])
    image_id = dry.docker(
        ["image", "inspect", "--format", "{{.Id}}", pinned_ref]
    ).stdout.strip()
    if image_id != expected_image_id:
        raise CandidateError(
            f"pulled image ID {image_id} does not match built local image ID "
            f"{expected_image_id}"
        )
    repo_digests = json.loads(
        dry.docker(
            ["image", "inspect", "--format", "{{json .RepoDigests}}", image_id]
        ).stdout
    )
    if pinned_ref not in repo_digests:
        raise CandidateError(
            f"pulled image RepoDigests lacks exact reference {pinned_ref}: "
            f"{repo_digests}"
        )
    return image_id, pinned_ref


def _check_build_evidence(out_dir: Path, manifest: dict, receipt: dict,
                          build_digest: str) -> None:
    """Require the publish job's output and the two recorded GitHub attestations."""
    _verify_digest_matches(build_digest, receipt["digest"])
    try:
        record = json.loads((out_dir / "attestation-record.json").read_text(
            encoding="utf-8"
        ))
        sbom_sha = dry.sha256_file(out_dir / dry.SBOM_FILE)
    except (OSError, ValueError) as exc:
        raise CandidateError(f"cannot read candidate build evidence: {exc}") from exc
    if not isinstance(record, dict) or not all(
        record.get(key) for key in ("provenance_id", "sbom_id")
    ):
        raise CandidateError("missing GitHub provenance or SBOM attestation ID")
    expected = {
        "subject_name": CANDIDATE_REGISTRY,
        "subject_digest": receipt["digest"],
        "pull_reference": f"{CANDIDATE_REGISTRY}@{receipt['digest']}",
        "sbom_sha256": sbom_sha,
    }
    for key, value in expected.items():
        if record.get(key) != value:
            raise CandidateError(f"attestation record mismatch: {key}")
    if manifest.get("sbom_sha256") != sbom_sha:
        raise CandidateError("candidate SBOM does not match build manifest")


def run_validate() -> dict:
    version = validate_version(os.environ.get("XDNA1_CANDIDATE_VERSION", ""))
    source_sha = validate_source_sha(
        os.environ.get("XDNA1_CANDIDATE_SOURCE_SHA", "")
    )
    registry = validate_publish_registry(
        os.environ.get("XDNA1_CANDIDATE_REGISTRY", CANDIDATE_REGISTRY)
    )
    out_dir = CANDIDATE_OUT
    manifest = json.loads(
        (out_dir / MANIFEST_FILE).read_text(encoding="utf-8")
    )
    receipt = json.loads(
        (out_dir / RECEIPT_FILE).read_text(encoding="utf-8")
    )
    if manifest.get("version") != version or manifest.get("source_sha") != source_sha:
        raise CandidateError("manifest version/source does not match dispatch")
    if receipt.get("version") != version or receipt.get("source_sha") != source_sha:
        raise CandidateError("registry receipt version/source does not match dispatch")
    if receipt.get("registry") != registry:
        raise CandidateError("registry receipt does not match approved registry")
    digest = validate_digest(receipt.get("digest", ""))
    if manifest.get("image_digest") != digest or not manifest.get("published"):
        raise CandidateError("manifest lacks published registry digest")
    component_map = json.loads(dry.COMPONENT_MAP.read_text(encoding="utf-8"))
    errors = []
    qualification = {
        "schema_version": 1,
        "qualified": False,
        "version": version,
        "source_sha": source_sha,
        "registry": registry,
        "registry_digest": digest,
        "pull_reference": f"{registry}@{digest}",
        "local_image_id": receipt.get("local_image_id"),
        "checked_at": now_utc(),
        "errors": errors,
    }
    try:
        _check_build_evidence(
            out_dir, manifest, receipt, os.environ.get("XDNA1_CANDIDATE_DIGEST", "")
        )
        image_id, pinned_ref = _verify_pull_reference(
            registry, digest, receipt.get("local_image_id", "")
        )
        sanity = json.loads(
            (out_dir / dry.SANITY_SUMMARY_FILE).read_text(encoding="utf-8")
        )
        build_library = sanity["components"]["library"]["sha256"]
        build_launcher = sanity["components"]["launcher"]["sha256"]
        details = _require_identity_and_library(
            image_id, manifest, build_library, build_launcher, digest, True,
            component_map,
        )
        qualification.update({
            "qualified": True,
            "pulled_image_id": image_id,
            "pull_reference": pinned_ref,
            "identity": {
                "labels": details["labels"],
                "baked": details["baked"],
                "version_output": details["version_output"],
            },
            "image_configuration": {
                "os": details["os"],
                "architecture": details["architecture"],
                "default_user": details["default_user"],
                "env_names": details["env_names"],
            },
            "packaged_library": details["library"],
            "worker_launcher": details["launcher"],
            "legal": details["legal"],
        })
        write_json(out_dir / QUALIFICATION_FILE, qualification)
        append_github_output({
            "qualified": "true",
            "pull_reference": pinned_ref,
        })
        print(json.dumps(qualification, indent=2, sort_keys=True))
        return qualification
    except (CandidateError, dry.DryRunError) as exc:
        errors.append(str(exc))
        write_json(out_dir / QUALIFICATION_FILE, qualification)
        append_github_output({"qualified": "false"})
        raise CandidateError(
            f"post-push candidate validation failed: {exc}"
        ) from exc
    finally:
        try:
            dry.write_checksums(out_dir)
        except OSError:
            pass


def _expect_reject(name: str, func) -> dict:
    try:
        func()
    except (CandidateError, dry.DryRunError) as exc:
        return {
            "name": name,
            "expected": "reject",
            "observed": "reject",
            "ok": True,
            "reason": str(exc)[:240],
        }
    return {
        "name": name,
        "expected": "reject",
        "observed": "accept",
        "ok": False,
        "reason": "validator accepted tampered input",
    }


def _rehearsal_negative_tests(registry: str, version: str,
                              result: dict, pulled: dict) -> list[dict]:
    sanity = result["sanity"]
    identity = sanity["identity"]
    manifest = result["manifest"]
    labels = dict(identity["labels"])
    labels[dry.LABEL_REVISION] = "0" * 40
    baked = dict(identity["baked"])
    baked["revision"] = "0" * 40
    bad_components = dict(pulled["components"])
    bad_components["project_license"] = False
    wrong_digest = "sha256:" + "0" * 64
    tests = [
        _expect_reject(
            "altered_identity",
            lambda: dry.validate_identity(
                manifest["version"], manifest["source_sha"],
                manifest["built_at"], labels, identity["baked"],
                identity["fxdna_version_output"], manifest,
                expected_image_digest=None, expected_published=False,
            ),
        ),
        _expect_reject(
            "altered_baked_identity",
            lambda: dry.validate_identity(
                manifest["version"], manifest["source_sha"],
                manifest["built_at"], identity["labels"], baked,
                identity["fxdna_version_output"], manifest,
                expected_image_digest=None, expected_published=False,
            ),
        ),
        _expect_reject(
            "wrong_digest",
            lambda: _verify_digest_matches(
                wrong_digest, result["rehearsal_receipt"]["rehearsal_registry_digest"]
            ),
        ),
        _expect_reject(
            "missing_notice",
            lambda: dry.validate_required_components(bad_components),
        ),
        _expect_reject(
            "unapproved_publication",
            lambda: validate_candidate_request(
                version=NON_REHEARSAL_PROBE_VERSION,
                source_sha=manifest["source_sha"],
                approval="", publish_requested="true",
                publish_enabled="true", git_ref=MAIN_REF,
                github_sha=manifest["source_sha"],
                head_sha=manifest["source_sha"],
                main_sha=manifest["source_sha"],
            ),
        ),
        _expect_reject(
            "publish_disabled_default",
            lambda: validate_candidate_request(
                version=NON_REHEARSAL_PROBE_VERSION,
                source_sha=manifest["source_sha"],
                approval=APPROVAL_TOKEN, publish_requested="false",
                publish_enabled="true", git_ref=MAIN_REF,
                github_sha=manifest["source_sha"],
                head_sha=manifest["source_sha"],
                main_sha=manifest["source_sha"],
            ),
        ),
        _expect_reject(
            "existing_tag",
            lambda: check_registry_tag_unused(registry, version),
        ),
    ]
    if not all(item["ok"] for item in tests):
        raise CandidateError(
            "rehearsal negative tests did not all reject: "
            + json.dumps([item for item in tests if not item["ok"]])
        )
    return tests


def _verify_digest_matches(digest: str, expected_digest: str) -> None:
    digest = validate_digest(digest)
    expected_digest = validate_digest(expected_digest)
    if digest != expected_digest:
        raise CandidateError(
            f"registry digest mismatch: got {digest}, expected {expected_digest}"
        )


def _rehearsal_clean_local_image(image_id: str, local_tag: str,
                                 registry_tag: str) -> None:
    for ref in (local_tag, registry_tag):
        dry.docker(["image", "rm", "-f", ref], check=False)
    dry.docker(["image", "rm", "-f", image_id], check=False)


def run_rehearsal() -> dict:
    version = os.environ.get("XDNA1_CANDIDATE_VERSION", REHEARSAL_VERSION)
    if version != REHEARSAL_VERSION:
        raise CandidateError(
            f"rehearsal mode requires version {REHEARSAL_VERSION}, got {version!r}"
        )
    registry = validate_rehearsal_registry(
        os.environ.get("XDNA1_CANDIDATE_REGISTRY", "")
    )
    meta = dry.checkout_metadata()
    revision = meta["source_sha"]
    created = now_utc()
    local_tag = "xdna1-rehearsal:local"
    print(f"building {local_tag} at {revision} ({version})...")
    image_id, inspect = dry.build_image(
        version, revision, created, image_tag=local_tag
    )
    result = dry.run_image_checks(
        version=version, image_id=image_id, inspect=inspect, meta=meta,
        out_dir=REHEARSAL_OUT, release_kind="xdna1-candidate-rehearsal",
        image_ref=f"{registry}:{version}", image_digest=None, published=False,
        created=created,
        extra_manifest={
            "rehearsal": True,
            "registry_receipt": None,
            "candidate_workflow": ".github/workflows/xdna1-candidate.yml",
        },
    )
    registry_tag = f"{registry}:{version}"
    check_registry_tag_unused(registry, version)
    dry.docker(["tag", image_id, registry_tag])
    push_proc = dry.docker(["push", registry_tag])
    matches = re.findall(
        r"sha256:[0-9a-f]{64}", push_proc.stdout + push_proc.stderr
    )
    if not matches:
        raise CandidateError("rehearsal push produced no manifest digest")
    digest = validate_digest(matches[-1])
    pinned_ref = f"{registry}@{digest}"
    receipt = {
        "rehearsal": True,
        "rehearsal_version": version,
        "rehearsal_registry": registry,
        "rehearsal_registry_digest": digest,
        "rehearsal_pull_reference": pinned_ref,
        "real_registry_receipt": None,
        "published": False,
        "image_digest": None,
        "local_image_id": image_id,
    }
    _rehearsal_clean_local_image(image_id, local_tag, registry_tag)
    pulled_id, _ = _verify_pull_reference(
        registry, digest, image_id
    )
    component_map = json.loads(dry.COMPONENT_MAP.read_text(encoding="utf-8"))
    result["rehearsal_receipt"] = receipt
    pulled_details = _require_identity_and_library(
        pulled_id, result["manifest"],
        result["sanity"]["components"]["library"]["sha256"],
        result["sanity"]["components"]["launcher"]["sha256"],
        None, False, component_map,
    )
    negative = _rehearsal_negative_tests(
        registry, version, result,
        {"components": dry.inspect_components(pulled_id)["components"]},
    )
    summary = {
        "schema_version": 1,
        "status": "PASS",
        "rehearsal": True,
        "rehearsal_version": version,
        "source_sha": revision,
        "source_tree": meta["source_tree"],
        "checkout_kind": meta["checkout_kind"],
        "pr_head_sha": meta["pr_head_sha"],
        "pr_test_merge_sha": meta["pr_test_merge_sha"],
        "local_image_id": image_id,
        "rehearsal_registry_digest": digest,
        "rehearsal_pull_reference": pinned_ref,
        "pulled_image_id": pulled_id,
        "real_registry_receipt": None,
        "image_digest": None,
        "published": False,
        "post_pull": {
            "identity": {
                "baked": pulled_details["baked"],
                "version_output": pulled_details["version_output"],
            },
            "image_configuration": {
                "default_user": pulled_details["default_user"],
                "env_names": pulled_details["env_names"],
            },
            "packaged_library": pulled_details["library"],
            "legal": pulled_details["legal"],
        },
        "distribution_publication_ready": result["distribution"][
            "publication_gate"
        ]["available"],
        "distribution_blocked_reasons": result["distribution"][
            "publication_gate"
        ]["blocked_reasons"],
        "negative_tests": negative,
        "checked_at": now_utc(),
    }
    write_json(REHEARSAL_OUT / RECEIPT_FILE, receipt)
    write_json(REHEARSAL_OUT / REHEARSAL_FILE, summary)
    dry.write_checksums(REHEARSAL_OUT)
    print(json.dumps({
        "status": "PASS",
        "version": version,
        "source_sha": revision,
        "local_image_id": image_id,
        "rehearsal_registry_digest": digest,
        "rehearsal_pull_reference": pinned_ref,
        "pulled_image_id": pulled_id,
    }, indent=2, sort_keys=True))
    return summary


def _dispatch_mode(mode: str) -> dict:
    if mode == "guard":
        return run_guard()
    if mode == "publish":
        return run_publish()
    if mode == "validate":
        return run_validate()
    if mode == "rehearsal":
        return run_rehearsal()
    raise CandidateError(
        f"XDNA1_CANDIDATE_MODE must be guard/publish/validate/rehearsal: {mode!r}"
    )


def main() -> int:
    if len(sys.argv) > 1:
        print("usage: release_candidate.py (configure via environment)",
              file=sys.stderr)
        return 2
    mode = os.environ.get("XDNA1_CANDIDATE_MODE", "")
    try:
        _dispatch_mode(mode)
    except (CandidateError, dry.DryRunError) as exc:
        print(f"CANDIDATE FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"CANDIDATE PASS ({mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
