#!/usr/bin/env python3
"""XDNA1 appliance release dry run (OPEN-07).

Builds the standalone XDNA1 appliance image once on a hosted runner, verifies
the exact local image by ID, exercises the default non-root runtime, runs one
real CPU-only compile with stream checks, generates release records (manifest,
CycloneDX 1.5 SBOM, inventories, component map, checksums) and proves the
identity/missing-component gates reject tampered inputs. Never publishes.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.parse
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "release-out"
DOCKERFILE = REPO / "packaging" / "xdna1" / "Dockerfile"
COMPONENT_MAP = REPO / "packaging" / "xdna1" / "component-map.json"

VERSION = "0.0.0-rc.0"
TAG = "v" + VERSION
IMAGE_TAG = "xdna1-appliance:dry-run"
SOURCE_URL = "https://github.com/mitchins/frigate-xdna"
BASE_REPO = "docker.io/library/ubuntu"
BASE_TAG = "26.04"
BASE_DIGEST = "sha256:a8417def3fc37c2d8cf513fe69ef871d415a45a27847779fae461c5047710edd"
BASE_AMD64_DIGEST = (
    "sha256:59ece4bf6b7ecc5850550e13c2703fd252715fa4b0108bddb402651f68274c4c"
)
EXPECTED_FROM = f"{BASE_REPO}@${{UBUNTU_DIGEST}}"

LABEL_SOURCE = "org.opencontainers.image.source"
LABEL_REVISION = "org.opencontainers.image.revision"
LABEL_VERSION = "org.opencontainers.image.version"
LABEL_CREATED = "org.opencontainers.image.created"
LABEL_LICENSES = "org.opencontainers.image.licenses"

REQUIREMENTS_BUILD = "packaging/xdna1/requirements-build.txt"
REQUIREMENTS_SERVE = "packaging/xdna1/requirements-serve.txt"
REQUIREMENTS_COMPILE = "packaging/xdna1/requirements-compile.txt"

REQUIRED_COMPONENTS = (
    "build_identity",
    "gcc_version",
    "legal_notices",
    "license_text",
    "component_map",
    "serve_python",
    "fxdna_cli",
    "compile_python",
    "libhostpass",
    "worker_launcher",
    "worker_imports",
)

FORBIDDEN_RECORD_SUFFIXES = (".onnx", ".rai", ".xclbin", ".bin", ".so")
SENSITIVE_ENV_NAMES = frozenset(
    {"PLUS_API_KEY", "B2_APP_KEY", "B2_APPLICATION_KEY", "SONAR_TOKEN",
     "GH_TOKEN", "GITHUB_TOKEN"}
)
REVISION_RE = r"[0-9a-f]{40}"
SHA256_RE = r"[0-9a-f]{64}"
SERVE_PYTHON = "/opt/fxdna/venv/bin/python"
COMPILE_PYTHON = "/opt/fxdna/compile-venv/bin/python"
COMPILE_MODULE = "frigate_xdna.backends.xdna1.compile_model"
SH = "/bin/sh"
APT_PACKAGES_FILE = "apt-packages.txt"
PY_SERVE_FILE = "python-serve-packages.json"
PY_COMPILE_FILE = "python-compile-packages.json"
COMPONENT_MAP_OUT = "xdna1-component-map.json"
COMPILE_SUMMARY_FILE = "compile-summary.json"
RECONCILIATION_FILE = "requirements-reconciliation.json"
SANITY_SUMMARY_FILE = "sanity-summary.json"
SBOM_FILE = "sbom.json"
MANIFEST_FILE = "release-manifest.json"
CHECKSUMS_FILE = "checksums.sha256"
SCRATCH_DIR = "/data/fxdna-dry-run"

COMPONENT_INSPECT_PY = r"""
import hashlib
import json
import os
import sys

from frigate_xdna.backends.xdna1 import hostpass
import frigate_xdna.backends.xdna1.fxdna_worker_xdna1 as worker


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_info(path):
    stat = os.stat(path)
    return {
        "path": path,
        "uid": stat.st_uid,
        "gid": stat.st_gid,
        "mode": oct(stat.st_mode & 0o777),
        "sha256": sha256_file(path),
    }


library = hostpass._resolve_so()
launcher = os.path.join(hostpass._here, "fxdna-worker-xdna1")
legal_paths = {
    "third_party_notices": "/opt/fxdna/legal/THIRD_PARTY_NOTICES.md",
    "llvm_exception_license": (
        "/opt/fxdna/legal/licenses/Apache-2.0-with-LLVM-exception.txt"
    ),
    "component_map": "/opt/fxdna/legal/xdna1-component-map.json",
}
components = {
    "build_identity": os.path.isfile("/opt/fxdna/build-identity.json"),
    "gcc_version": os.path.isfile("/opt/fxdna/gcc-version.txt"),
    "legal_notices": os.path.isfile(legal_paths["third_party_notices"]),
    "license_text": os.path.isfile(legal_paths["llvm_exception_license"]),
    "component_map": os.path.isfile(legal_paths["component_map"]),
    "serve_python": os.access("/opt/fxdna/venv/bin/python", os.X_OK),
    "fxdna_cli": os.access("/opt/fxdna/venv/bin/fxdna", os.X_OK),
    "compile_python": os.access("/opt/fxdna/compile-venv/bin/python", os.X_OK),
    "libhostpass": (
        os.path.isfile(library) and os.path.dirname(library) == hostpass._here
    ),
    "worker_launcher": (
        os.path.isfile(launcher) and os.access(launcher, os.X_OK)
    ),
    "worker_imports": worker._IMPORT_ERROR is None,
}
legal_hashes = {
    name: sha256_file(path) if os.path.isfile(path) else None
    for name, path in legal_paths.items()
}
print(json.dumps({
    "uid": os.getuid(),
    "gid": os.getgid(),
    "python": sys.version.split()[0],
    "components": components,
    "worker_import_error": (
        None if worker._IMPORT_ERROR is None else str(worker._IMPORT_ERROR)
    ),
    "library": file_info(library),
    "launcher": file_info(launcher),
    "gcc_version": open("/opt/fxdna/gcc-version.txt", encoding="utf-8").read().strip(),
    "legal_hashes": legal_hashes,
}, sort_keys=True))
"""

COMPILE_ENV_PY = r"""
import importlib.util
import json
import sys

import aie
import onnx
import frigate_xdna.backends.xdna1.compile_model as compile_model

print(json.dumps({
    "python": sys.version.split()[0],
    "prefix": sys.prefix,
    "aie": aie.__file__,
    "onnx": onnx.__version__,
    "compile_model": compile_model.__name__,
    "has_onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
}, sort_keys=True))
"""

INVENTORY_PY = r"""
import importlib.metadata as metadata
import json
import re
import sys

packages = {}
for dist in metadata.distributions():
    name = dist.metadata.get("Name")
    if not name:
        continue
    key = re.sub(r"[-_.]+", "-", name).lower()
    packages[key] = {"name": name, "version": dist.version}
print(json.dumps({
    "python": sys.version.split()[0],
    "prefix": sys.prefix,
    "packages": [packages[key] for key in sorted(packages)],
}, sort_keys=True))
"""

FIXTURE_PY = r"""
import hashlib
import json

import numpy as np
from onnx import TensorProto, helper, numpy_helper, save, shape_inference


def weight(rng, name, shape):
    return numpy_helper.from_array(
        (rng.standard_normal(shape) * 0.1).astype(np.float32), name
    )


rng = np.random.default_rng(1)
inits = [
    weight(rng, "w0", (32, 3, 3, 3)),
    numpy_helper.from_array(np.zeros(32, np.float32), "b0"),
    weight(rng, "w1", (32, 32, 1, 1)),
    numpy_helper.from_array(np.zeros(32, np.float32), "b1"),
    weight(rng, "w2", (32, 32, 1, 1)),
    numpy_helper.from_array(np.zeros(32, np.float32), "b2"),
]
nodes = [
    helper.make_node(
        "Conv", ["images", "w0", "b0"], ["c0"], name="/m/c0",
        strides=[2, 2], pads=[1, 1, 1, 1], kernel_shape=[3, 3],
    ),
    helper.make_node(
        "Conv", ["c0", "w1", "b1"], ["c1"], name="/m/c1",
        strides=[1, 1], pads=[0, 0, 0, 0], kernel_shape=[1, 1],
    ),
    helper.make_node(
        "MaxPool", ["c1"], ["p1"], name="/m/p1",
        kernel_shape=[5, 5], strides=[1, 1], pads=[2, 2, 2, 2],
    ),
    helper.make_node(
        "Conv", ["p1", "w2", "b2"], ["c2"], name="/m/c2",
        strides=[1, 1], pads=[0, 0, 0, 0], kernel_shape=[1, 1],
    ),
]
graph = helper.make_graph(
    nodes, "tiny",
    [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
    [helper.make_tensor_value_info("c2", TensorProto.FLOAT, None)],
    inits,
)
model = shape_inference.infer_shapes(
    helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
)
path = "/data/fxdna-dry-run/model.onnx"
save(model, path)
with open(path, "rb") as handle:
    data = handle.read()
print(json.dumps({
    "path": path,
    "sha256": hashlib.sha256(data).hexdigest(),
    "bytes": len(data),
    "input_shape": [1, 3, 64, 64],
    "opset": 14,
}, sort_keys=True))
"""

READBACK_PY = r"""
import hashlib
import json

from frigate_xdna.backends.xdna1 import plan_io

artifact = "/data/fxdna-dry-run/model.rai"
model_path = "/data/fxdna-dry-run/model.onnx"
with open(model_path, "rb") as handle:
    model_bytes = handle.read()
with open(artifact, "rb") as handle:
    artifact_bytes = handle.read()
manifest, members = plan_io.read(artifact)
segments = manifest["plan"]["segments"]
expected_members = sorted(
    f"seg{int(a)}_{int(b)}.bin" for a, b in segments
)
actual_members = sorted(
    name for name in members
    if name.startswith("seg") and name.endswith(".bin")
)
print(json.dumps({
    "format": manifest.get("format"),
    "target": manifest.get("dev"),
    "source_sha256": manifest.get("source_sha256"),
    "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
    "artifact_sha256": hashlib.sha256(artifact_bytes).hexdigest(),
    "artifact_bytes": len(artifact_bytes),
    "layers": manifest.get("layers"),
    "segments": segments,
    "expected_segment_members": expected_members,
    "actual_segment_members": actual_members,
    "member_names": sorted(members),
}, sort_keys=True))
"""

HYGIENE_PY = r"""
import json
import os
import re

allowed_model = re.compile(
    r"^/opt/fxdna/(?:venv|compile-venv)/lib/python\d+\.\d+/site-packages/"
    r"(?:onnx/backend/test/|onnxruntime/datasets/)"
)
unexpected_models = []
allowed_model_fixtures = 0
for root in ("/opt", "/usr/local", "/root", "/home", "/data"):
    if not os.path.isdir(root):
        continue
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            if not filename.endswith((".onnx", ".rai")):
                continue
            path = os.path.join(dirpath, filename)
            if allowed_model.match(path):
                allowed_model_fixtures += 1
            else:
                unexpected_models.append(path)

project_test_files = []
for dirpath, _dirnames, filenames in os.walk("/opt/fxdna"):
    for filename in filenames:
        path = os.path.join(dirpath, filename)
        if (
            filename.startswith("test_xdna1_")
            or "/tests/upstream/" in path
            or "/tests/fixtures/" in path
        ):
            project_test_files.append(path)

forbidden_exact = [
    "/opt/xilinx-xrt",
    "/opt/flexmlrt",
    "/opt/fxdna/calib",
    "/opt/fxdna/native",
    "/opt/fxdna/manager",
    "/opt/fxdna/recipes/vendor-files.manifest.json",
    "/opt/fxdna/recipes/vendor.lock.json",
    "/opt/fxdna/legal/component-map.json",
]
forbidden_names = {
    "libflexmlrt.so",
    "vendor-files.manifest.json",
    "vendor.lock.json",
    "amd-end-user-license-agreement.pdf",
}
vendor_paths = [path for path in forbidden_exact if os.path.exists(path)]
for root in ("/opt", "/usr/local", "/root"):
    if not os.path.isdir(root):
        continue
    for dirpath, _dirnames, filenames in os.walk(root):
        for filename in filenames:
            if (
                filename in forbidden_names
                or filename.startswith("libxrt_core.so.2.25")
                or (filename.startswith("ryzen-ai-") and filename.endswith(".pdf"))
            ):
                vendor_paths.append(os.path.join(dirpath, filename))

print(json.dumps({
    "unexpected_models": sorted(unexpected_models),
    "allowed_model_fixtures": allowed_model_fixtures,
    "project_test_files": sorted(project_test_files),
    "proprietary_vendor_paths": sorted(set(vendor_paths)),
}, sort_keys=True))
"""

MARKER_GREP = "grep -rIl 'FXDNA-TEST-FIXTURE' /opt/fxdna 2>/dev/null || true"
CREDENTIAL_GREP = (
    "grep -rIlE 'PLUS_API_KEY=.{4,}|ghp_|github_pat_|xox[bap]-|"
    "B2_APPLICATION_KEY=.{4,}|SONAR_TOKEN=.{4,}' /opt/fxdna 2>/dev/null || true"
)


class DryRunError(RuntimeError):
    """A dry-run check failed."""


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_cmd(cmd: list[str], *, input_text: str | None = None,
            check: bool = True, env: dict | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, input=input_text, text=True, capture_output=True, env=env
    )
    if check and proc.returncode != 0:
        raise DryRunError(
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"stdout: {proc.stdout[-1500:]}\nstderr: {proc.stderr[-1500:]}"
        )
    return proc


def docker(args: list[str], *, check: bool = True,
           input_text: str | None = None) -> subprocess.CompletedProcess:
    return run_cmd(["docker", *args], check=check, input_text=input_text)


def restricted_run(image_id: str, args: list[str], *,
                   entrypoint: str | None = None,
                   input_text: str | None = None,
                   check: bool = True) -> subprocess.CompletedProcess:
    cmd = [
        "docker", "run", "--rm", "--network", "none", "--read-only",
        "--tmpfs", "/tmp:rw,mode=1777,size=2g",
        "--tmpfs", "/data:rw,mode=1777,size=1g",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
    ]
    if input_text is not None:
        cmd.append("-i")
    if entrypoint is not None:
        cmd.extend(["--entrypoint", entrypoint])
    cmd.append(image_id)
    cmd.extend(args)
    return run_cmd(cmd, input_text=input_text, check=check)


def container_exec(container: str, args: list[str], *,
                   input_text: str | None = None,
                   extra_env: dict | None = None) -> subprocess.CompletedProcess:
    cmd = ["docker", "exec"]
    if input_text is not None:
        cmd.append("-i")
    for key, value in (extra_env or {}).items():
        cmd.extend(["--env", f"{key}={value}"])
    cmd.append(container)
    cmd.extend(args)
    return run_cmd(cmd, input_text=input_text)


def git_value(*args: str) -> str:
    return run_cmd(["git", "-C", str(REPO), *args]).stdout.strip()


def _validate_sha(label: str, value: str) -> None:
    if not re.fullmatch(REVISION_RE, value):
        raise DryRunError(f"malformed {label}: {value!r}")


def _checkout_kind(event: str, pr_head: str, revision: str) -> str:
    if event != "pull_request":
        return "branch_head" if event == "push" else "local_checkout"
    if not pr_head:
        return "pull_request"
    if pr_head == revision:
        return "pull_request_head"
    return "pull_request_test_merge"


def checkout_metadata() -> dict:
    if git_value("status", "--porcelain"):
        raise DryRunError("refusing dry run from a dirty checkout")
    revision = git_value("rev-parse", "HEAD")
    tree = git_value("rev-parse", "HEAD^{tree}")
    _validate_sha("HEAD revision", revision)
    _validate_sha("HEAD tree", tree)
    github_sha = os.environ.get("GITHUB_SHA", "").strip()
    if github_sha and github_sha != revision:
        raise DryRunError(
            f"GITHUB_SHA {github_sha} does not match checkout HEAD {revision}"
        )
    event = os.environ.get("EVENT_NAME") or os.environ.get(
        "GITHUB_EVENT_NAME", ""
    )
    event = event or "local"
    pr_head = os.environ.get("PR_HEAD_SHA", "").strip()
    pr_base = os.environ.get("PR_BASE_SHA", "").strip()
    if pr_head:
        _validate_sha("PR_HEAD_SHA", pr_head)
    if pr_base:
        _validate_sha("PR_BASE_SHA", pr_base)
    kind = _checkout_kind(event, pr_head, revision)
    branch_head = pr_head if kind.startswith("pull_request") and pr_head else revision
    return {
        "source_sha": revision,
        "source_tree": tree,
        "checkout_kind": kind,
        "branch_head_sha": branch_head,
        "pr_head_sha": pr_head or None,
        "pr_base_sha": pr_base or None,
        "pr_test_merge_sha": (
            revision if kind == "pull_request_test_merge" else None
        ),
    }


def check_dockerfile_pins(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not re.search(
        r"(?m)^ARG UBUNTU_DIGEST=" + re.escape(BASE_DIGEST) + r"$", text
    ):
        raise DryRunError("Dockerfile does not pin the verified UBUNTU_DIGEST")
    froms = re.findall(r"(?m)^FROM\s+(\S+)(?:\s+AS\s+(\S+))?$", text)
    if len(froms) != 2:
        raise DryRunError(f"expected 2 Dockerfile stages, found {len(froms)}")
    for image, _stage in froms:
        if image != EXPECTED_FROM:
            raise DryRunError(
                f"Dockerfile stage is not digest-pinned as expected: {image!r}"
            )
    for needle in (
        REQUIREMENTS_BUILD,
        "--require-hashes",
        "/opt/fxdna/build-identity.json",
        LABEL_SOURCE,
        LABEL_REVISION,
        LABEL_VERSION,
        LABEL_CREATED,
    ):
        if needle not in text:
            raise DryRunError(f"Dockerfile is missing required input: {needle}")
    return {
        "dockerfile": str(path.relative_to(REPO)),
        "base_image": BASE_REPO,
        "base_tag": BASE_TAG,
        "base_digest": BASE_DIGEST,
        "base_amd64_digest": BASE_AMD64_DIGEST,
        "stages": [stage or "" for _image, stage in froms],
    }


def _new_requirement_block(path: Path, raw: str, stripped: str) -> dict:
    match = re.match(r"^([A-Za-z0-9_.-]+)==([^\s\\]+)\s*\\?$", stripped)
    if not match:
        raise DryRunError(f"unparsed requirement in {path}: {raw!r}")
    return {
        "name": match.group(1),
        "version": match.group(2),
        "hashes": 1 if "--hash=sha256:" in stripped else 0,
    }


def _add_hash_line(path: Path, current: dict | None, stripped: str) -> None:
    if current is None:
        raise DryRunError(f"orphan hash line in {path}")
    if "--hash=sha256:" in stripped:
        current["hashes"] += 1


def _read_requirement_blocks(path: Path) -> list[dict]:
    blocks = []
    current = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw[0].isspace() or stripped.startswith("--hash"):
            _add_hash_line(path, current, stripped)
            continue
        current = _new_requirement_block(path, raw, stripped)
        blocks.append(current)
    return blocks


def parse_requirement_file(path: Path) -> dict:
    blocks = _read_requirement_blocks(path)
    if not blocks:
        raise DryRunError(f"no pinned requirements in {path}")
    result = {}
    for entry in blocks:
        if entry["hashes"] < 1:
            raise DryRunError(f"{entry['name']} in {path} lacks a sha256 hash")
        key = normalize_name(entry["name"])
        if key in result:
            raise DryRunError(f"duplicate requirement {key} in {path}")
        result[key] = entry["version"]
    return result


def build_image(version: str, revision: str, created: str) -> tuple[str, dict]:
    cmd = [
        "docker", "buildx", "build", "--load", "--platform", "linux/amd64",
        "--build-arg", f"FXDNA_VERSION={version}",
        "--build-arg", f"FXDNA_REVISION={revision}",
        "--build-arg", f"FXDNA_CREATED={created}",
        "-f", str(DOCKERFILE), "-t", IMAGE_TAG, str(REPO),
    ]
    proc = run_cmd(cmd, check=False)
    if proc.returncode != 0:
        raise DryRunError(
            "docker build failed:\n" + (proc.stdout + proc.stderr)[-3000:]
        )
    image_id = docker(
        ["image", "inspect", "--format", "{{.Id}}", IMAGE_TAG]
    ).stdout.strip()
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise DryRunError(f"unexpected local image ID: {image_id!r}")
    inspect = json.loads(
        docker(["image", "inspect", image_id]).stdout
    )[0]
    if inspect.get("Id") != image_id:
        raise DryRunError("local image ID changed during inspection")
    if inspect.get("Os") != "linux" or inspect.get("Architecture") != "amd64":
        raise DryRunError(
            f"image platform is {inspect.get('Os')}/{inspect.get('Architecture')}"
        )
    return image_id, inspect


def check_image_env(env_entries: list[str]) -> list[str]:
    names = []
    for entry in env_entries:
        name, _, value = entry.partition("=")
        names.append(name)
        if name in SENSITIVE_ENV_NAMES:
            raise DryRunError(f"sensitive environment name in image: {name}")
        if re.search(r"ghp_|github_pat_|xox[bap]-", value):
            raise DryRunError(f"sensitive credential value in image env: {name}")
    return sorted(names)


def read_baked_identity(image_id: str) -> dict:
    proc = restricted_run(
        image_id, ["/opt/fxdna/build-identity.json"], entrypoint="/bin/cat"
    )
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"baked build identity is not JSON: {exc}") from exc


def get_version_output(image_id: str) -> str:
    proc = restricted_run(image_id, ["--version"])
    return proc.stdout.strip()


def _check_help(image_id: str) -> int:
    proc = restricted_run(image_id, ["--help"])
    if "usage:" not in proc.stdout.lower() or "health" not in proc.stdout:
        raise DryRunError("fxdna --help output is missing expected commands")
    return proc.returncode


def _check_doctor(image_id: str) -> tuple[int, dict]:
    proc = restricted_run(image_id, ["doctor"])
    try:
        doctor = json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"fxdna doctor output is not JSON: {exc}") from exc
    if doctor.get("note") != "passive checks only; no NPU probed":
        raise DryRunError("fxdna doctor did not report passive-only checks")
    if not isinstance(doctor.get("checks"), list) or not doctor["checks"]:
        raise DryRunError("fxdna doctor returned no checks")
    return proc.returncode, doctor


def _check_health_ready(image_id: str) -> tuple[int, dict]:
    proc = restricted_run(image_id, ["health", "--ready"], check=False)
    if proc.returncode != 3:
        raise DryRunError(
            f"health --ready without daemon returned {proc.returncode}, want 3"
        )
    try:
        health = json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"health --ready output is not JSON: {exc}") from exc
    if health.get("alive") is not False or health.get("ready") is not False:
        raise DryRunError("health --ready without daemon did not report unavailable")
    if "daemon unreachable" not in str(health.get("reason", "")):
        raise DryRunError("health --ready reason is not daemon-unreachable")
    return proc.returncode, health


def check_help_doctor_health(image_id: str) -> dict:
    help_exit = _check_help(image_id)
    doctor_exit, doctor = _check_doctor(image_id)
    health_exit, health = _check_health_ready(image_id)
    return {
        "help_exit": help_exit,
        "doctor_exit": doctor_exit,
        "doctor": doctor,
        "health_ready_exit": health_exit,
        "health_ready": health,
    }


def inspect_components(image_id: str) -> dict:
    proc = restricted_run(
        image_id, ["-"], entrypoint=SERVE_PYTHON,
        input_text=COMPONENT_INSPECT_PY,
    )
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"component inspection output is not JSON: {exc}") from exc


def validate_required_components(components: dict) -> bool:
    missing = [name for name in REQUIRED_COMPONENTS if not components.get(name)]
    if missing:
        raise DryRunError("missing required components: " + ", ".join(missing))
    return True


def check_compile_environment(image_id: str) -> dict:
    proc = restricted_run(
        image_id, ["-"], entrypoint=COMPILE_PYTHON,
        input_text=COMPILE_ENV_PY,
    )
    try:
        info = json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"compile env output is not JSON: {exc}") from exc
    if info.get("has_onnxruntime") is not False:
        raise DryRunError("compile environment unexpectedly has onnxruntime")
    if info.get("compile_model") != COMPILE_MODULE:
        raise DryRunError("compile environment did not import compile_model")
    return info


def get_compiler_identity(image_id: str) -> dict:
    proc = restricted_run(
        image_id,
        ["-m", COMPILE_MODULE, "--identity"],
        entrypoint=COMPILE_PYTHON,
    )
    try:
        ident = json.loads(proc.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise DryRunError(f"compiler --identity output is not JSON: {exc}") from exc
    for key in ("recipe_config_sha256", "payload_sha256"):
        if not re.fullmatch(SHA256_RE, str(ident.get(key, ""))):
            raise DryRunError(f"compiler identity has invalid {key}")
    toolchain = str(ident.get("toolchain", ""))
    if "mlir-aie=" not in toolchain or "llvm-aie=" not in toolchain:
        raise DryRunError(f"compiler identity toolchain is incomplete: {toolchain!r}")
    return ident


def check_hygiene(image_id: str) -> dict:
    proc = restricted_run(
        image_id, ["-"], entrypoint=SERVE_PYTHON,
        input_text=HYGIENE_PY,
    )
    try:
        hygiene = json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"hygiene scan output is not JSON: {exc}") from exc
    marker = restricted_run(image_id, ["-c", MARKER_GREP], entrypoint=SH)
    creds = restricted_run(image_id, ["-c", CREDENTIAL_GREP], entrypoint=SH)
    hygiene["test_fixture_markers"] = [
        line for line in marker.stdout.splitlines() if line.strip()
    ]
    hygiene["credential_matches"] = [
        line for line in creds.stdout.splitlines() if line.strip()
    ]
    for key in (
        "unexpected_models",
        "project_test_files",
        "test_fixture_markers",
        "credential_matches",
        "proprietary_vendor_paths",
    ):
        if hygiene.get(key):
            raise DryRunError(f"hygiene check failed ({key}): {hygiene[key]}")
    return hygiene


def check_legal(components: dict, component_map: dict) -> dict:
    if component_map.get("schema_version") != 1:
        raise DryRunError("component map schema_version is not 1")
    if not component_map.get("components") or not component_map.get(
        "distribution_review_gaps"
    ):
        raise DryRunError("component map is missing components or review gaps")
    notices = []
    expected = {
        "third_party_notices": "THIRD_PARTY_NOTICES.md",
        "llvm_exception_license": "licenses/Apache-2.0-with-LLVM-exception.txt",
        "component_map": "packaging/xdna1/component-map.json",
    }
    image_hashes = components["legal_hashes"]
    for key, repo_rel in expected.items():
        repo_hash = sha256_file(REPO / repo_rel)
        image_hash = image_hashes.get(key)
        if image_hash != repo_hash:
            raise DryRunError(
                f"legal/notice mismatch for {repo_rel}: image {image_hash} "
                f"!= repo {repo_hash}"
            )
        notices.append(
            {"name": key, "repo_path": repo_rel, "sha256": repo_hash}
        )
    return {"notices": notices, "ok": True}


def apt_inventory(image_id: str) -> list[dict]:
    proc = restricted_run(
        image_id,
        ["-c", "dpkg-query -W -f='${Package} ${Version} ${Architecture}\\n' | sort"],
        entrypoint=SH,
    )
    packages = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 3:
            raise DryRunError(f"unexpected dpkg-query line: {line!r}")
        packages.append(
            {"name": parts[0], "version": parts[1], "arch": parts[2]}
        )
    if not packages:
        raise DryRunError("apt package inventory is empty")
    return packages


def python_inventory(image_id: str, python_path: str) -> dict:
    proc = restricted_run(
        image_id, ["-"], entrypoint=python_path, input_text=INVENTORY_PY
    )
    try:
        return json.loads(proc.stdout)
    except ValueError as exc:
        raise DryRunError(f"python inventory output is not JSON: {exc}") from exc


def reconcile_one(pins: dict, inventory: dict) -> dict:
    installed = {
        normalize_name(pkg["name"]): pkg["version"]
        for pkg in inventory["packages"]
    }
    missing = sorted(name for name in pins if name not in installed)
    mismatched = [
        {"package": name, "pinned": pins[name], "installed": installed[name]}
        for name in sorted(pins)
        if name in installed and installed[name] != pins[name]
    ]
    extras = [
        {"name": pkg["name"], "version": pkg["version"]}
        for pkg in inventory["packages"]
        if normalize_name(pkg["name"]) not in pins
    ]
    return {
        "pin_count": len(pins),
        "installed_count": len(installed),
        "missing": missing,
        "mismatched": mismatched,
        "extras": extras,
        "ok": not missing and not mismatched,
    }


def build_sbom(meta: dict, version: str, image_id: str, revision: str,
               apt_packages: list[dict], serve_inv: dict,
               compile_inv: dict, serve_pins: dict,
               compile_pins: dict, component_map_sha: str) -> dict:
    components = []
    for pkg in apt_packages:
        name = pkg["name"]
        version_value = pkg["version"]
        arch = pkg["arch"]
        components.append({
            "type": "library",
            "bom-ref": f"deb:{name}@{version_value}/{arch}",
            "name": name,
            "version": version_value,
            "purl": (
                f"pkg:deb/ubuntu/{urllib.parse.quote(name, safe='')}"
                f"@{urllib.parse.quote(version_value, safe='')}?arch={arch}"
            ),
            "properties": [
                {"name": "fxdna:ecosystem", "value": "os-package"},
                {"name": "fxdna:architecture", "value": arch},
            ],
        })
    for env_name, env_path, inventory, pins in (
        ("serve", "/opt/fxdna/venv", serve_inv, serve_pins),
        ("compile", "/opt/fxdna/compile-venv", compile_inv, compile_pins),
    ):
        for pkg in inventory["packages"]:
            normalized = normalize_name(pkg["name"])
            components.append({
                "type": "library",
                "bom-ref": (
                    f"pypi:{env_name}:{normalized}@{pkg['version']}"
                ),
                "name": pkg["name"],
                "version": pkg["version"],
                "purl": (
                    f"pkg:pypi/{urllib.parse.quote(normalized, safe='')}"
                    f"@{urllib.parse.quote(pkg['version'], safe='')}"
                ),
                "properties": [
                    {"name": "fxdna:ecosystem", "value": "python"},
                    {"name": "fxdna:python-environment", "value": env_name},
                    {"name": "fxdna:environment-path", "value": env_path},
                    {
                        "name": "fxdna:pin-status",
                        "value": "pinned" if normalized in pins else "unpinned",
                    },
                ],
            })
    serial = uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"{SOURCE_URL}/sbom/xdna1/{image_id}/{version}/{revision}",
    )
    doc = {
        "$schema": "http://cyclonedx.org/schema/bom-1.5.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{serial}",
        "version": 1,
        "metadata": {
            "component": {
                "type": "container",
                "bom-ref": "xdna1-appliance",
                "name": "frigate-xdna-xdna1-appliance",
                "version": version,
                "properties": [
                    {"name": "fxdna:local-image-id", "value": image_id},
                    {"name": "fxdna:source-sha", "value": revision},
                    {"name": "fxdna:checkout-kind",
                     "value": meta["checkout_kind"]},
                    {"name": "fxdna:base-digest", "value": BASE_DIGEST},
                    {"name": "fxdna:component-map-sha256",
                     "value": component_map_sha},
                ],
            },
            "tools": [{"name": "fxdna-xdna1-release-dry-run", "version": "1"}],
        },
        "components": sorted(components, key=lambda item: item["bom-ref"]),
    }
    return doc


def validate_sbom(path: Path) -> dict:
    proc = run_cmd(
        [sys.executable, str(REPO / "tools/validate_sbom.py"), str(path)],
        check=False,
    )
    if proc.returncode != 0:
        raise DryRunError(
            f"validate_sbom.py rejected SBOM: {proc.stderr.strip()}"
        )
    if "ACCEPT" not in proc.stdout:
        raise DryRunError("validate_sbom.py did not report ACCEPT")
    return {
        "exit_code": proc.returncode,
        "stdout": proc.stdout.strip(),
        "stderr": proc.stderr.strip(),
        "ok": True,
    }


def _parse_phase_events(stdout: str) -> tuple[list[dict], list[str], dict]:
    phase_events = []
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and "phase" in event:
            phase_events.append(event)
    phases = [event["phase"] for event in phase_events]
    for required in ("PLANNING", "PLANNED", "PACKING", "DONE"):
        if required not in phases:
            raise DryRunError(
                f"compile output is missing phase {required}: {phases}"
            )
    if "STREAM" not in phases:
        raise DryRunError(f"compile built no streams: {phases}")
    planned = next(
        event for event in phase_events if event["phase"] == "PLANNED"
    )
    return phase_events, phases, planned


def _parse_stream_check(stdout: str) -> tuple[list[str], dict]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    checked = {}
    for line in lines:
        match = re.match(r"^(seg\d+_\d+)\s+\d+ layers, (\d+) problems$", line)
        if match:
            checked[match.group(1)] = int(match.group(2))
    return lines, checked


def _verify_readback(fixture: dict, planned: dict, readback: dict,
                     checked: dict, check_lines: list[str]) -> None:
    expected_segments = set()
    for a, b in readback["segments"]:
        expected_segments.add(f"seg{int(a)}_{int(b)}")
    if readback["format"] != "xdna1-bf16-v2":
        raise DryRunError(f"unexpected artifact format: {readback['format']}")
    if readback["target"] != "npu":
        raise DryRunError(f"artifact target is not npu: {readback['target']}")
    if not (
        fixture["sha256"] == readback["model_sha256"]
        == readback["source_sha256"]
    ):
        raise DryRunError("artifact source_sha256 does not match fixture")
    if readback["expected_segment_members"] != readback["actual_segment_members"]:
        raise DryRunError("artifact segment members do not match plan")
    if not expected_segments or set(checked) != expected_segments:
        raise DryRunError(
            f"check_stream segments {sorted(checked)} != "
            f"artifact segments {sorted(expected_segments)}"
        )
    if any(checked.values()):
        raise DryRunError(f"check_stream reported problems: {checked}")
    if "segments not in the plan" in "\n".join(check_lines):
        raise DryRunError("check_stream found unexpected extra segments")
    if planned.get("layers") != readback.get("layers"):
        raise DryRunError("artifact layer count does not match compile plan")
    if planned.get("segments") != len(readback["segments"]):
        raise DryRunError("artifact segment count does not match compile plan")


@contextmanager
def _compile_container(image_id: str) -> Iterator[str]:
    """Own only the container started here. Its tmpfs must be gone before PASS."""
    container_id = docker([
        "run", "-d", "--network", "none", "--read-only",
        "--tmpfs", "/tmp:rw,mode=1777,size=2g",
        "--tmpfs", "/data:rw,mode=1777,size=1g",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--entrypoint", SH, image_id, "-c", "sleep 900",
    ]).stdout.strip()
    try:
        yield container_id
    finally:
        # main() prints only the last DryRunError. Keep the first failure too.
        primary = sys.exception()
        try:
            docker(["rm", "-f", container_id])
        except DryRunError as cleanup:
            if primary is None:
                raise
            raise DryRunError(f"{primary}\nCleanup also failed: {cleanup}") from cleanup


def compile_fixture(image_id: str) -> dict:
    scratch = SCRATCH_DIR
    compile_env = {"HOME": f"{scratch}/home", "TMPDIR": f"{scratch}/temp"}
    with _compile_container(image_id) as container:
        container_exec(container, [
            SH, "-c",
            f"mkdir -p {scratch}/home {scratch}/temp {scratch}/build",
        ])
        fixture_proc = container_exec(
            container, [COMPILE_PYTHON, "-"],
            input_text=FIXTURE_PY, extra_env=compile_env,
        )
        fixture = json.loads(fixture_proc.stdout.strip().splitlines()[-1])
        compile_proc = container_exec(
            container, [
                COMPILE_PYTHON, "-m", COMPILE_MODULE,
                f"{scratch}/model.onnx", f"{scratch}/build",
                f"{scratch}/model.rai", "1", "npu",
            ],
            extra_env=compile_env,
        )
        phase_events, phases, planned = _parse_phase_events(compile_proc.stdout)
        check_stream_src = (REPO / "tools/xdna1/check_stream.py").read_text(
            encoding="utf-8"
        )
        check_proc = container_exec(
            container, [
                SERVE_PYTHON, "-", f"{scratch}/build",
                f"{scratch}/model.onnx",
            ],
            input_text=check_stream_src, extra_env=compile_env,
        )
        check_lines, checked = _parse_stream_check(check_proc.stdout)
        readback_proc = container_exec(
            container, [SERVE_PYTHON, "-"],
            input_text=READBACK_PY, extra_env=compile_env,
        )
        readback = json.loads(readback_proc.stdout.strip().splitlines()[-1])
        _verify_readback(fixture, planned, readback, checked, check_lines)
        summary = {
            "schema_version": 1,
            "target": "npu",
            "fixture": fixture,
            "compile": {
                "exit_code": compile_proc.returncode,
                "phases": phases,
                "phase_events": phase_events,
            },
            "artifact": {
                "format": readback["format"],
                "target": readback["target"],
                "source_sha256": readback["source_sha256"],
                "artifact_sha256": readback["artifact_sha256"],
                "artifact_bytes": readback["artifact_bytes"],
                "layers": readback["layers"],
                "segments": readback["segments"],
                "member_names": readback["member_names"],
                "verified": True,
            },
            "stream_check": {
                "tool": "tools/xdna1/check_stream.py",
                "exit_code": check_proc.returncode,
                "segments": checked,
                "output": check_lines,
                "all_segments_clean": True,
            },
        }
    summary["ephemeral_scratch_removed"] = True
    return summary


def validate_identity(version: str, revision: str, created: str,
                      labels: dict, baked: dict, version_output: str,
                      manifest: dict) -> bool:
    errors = []
    expected = [
        ("label.source", labels.get(LABEL_SOURCE), SOURCE_URL),
        ("label.revision", labels.get(LABEL_REVISION), revision),
        ("label.version", labels.get(LABEL_VERSION), version),
        ("label.created", labels.get(LABEL_CREATED), created),
        ("label.licenses-present", bool(labels.get(LABEL_LICENSES)), True),
        ("baked.keys", set(baked), {"schema_version", "version", "revision"}),
        ("baked.schema_version", baked.get("schema_version"), 1),
        ("baked.version", baked.get("version"), version),
        ("baked.revision", baked.get("revision"), revision),
        ("manifest.version", manifest.get("version"), version),
        ("manifest.source_sha", manifest.get("source_sha"), revision),
        ("manifest.built_at", manifest.get("built_at"), created),
        ("manifest.image_digest", manifest.get("image_digest"), None),
        ("manifest.published", manifest.get("published"), False),
    ]
    for name, got, want in expected:
        if got != want:
            errors.append(f"{name}: got {got!r}, want {want!r}")
    want_line = (
        f"fxdna {version} revision={revision} channel=release-candidate"
    )
    if version_output.strip() != want_line:
        errors.append(
            f"fxdna --version: got {version_output!r}, want {want_line!r}"
        )
    if errors:
        raise DryRunError("identity mismatch: " + "; ".join(errors))
    return True


def expect_reject(name: str, func) -> dict:
    try:
        func()
    except DryRunError as exc:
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


def run_negative_tests(version: str, revision: str, created: str,
                       labels: dict, baked: dict, version_output: str,
                       manifest: dict, components: dict) -> list[dict]:
    bad_labels = dict(labels)
    bad_labels[LABEL_REVISION] = "0" * 40
    bad_baked = dict(baked)
    bad_baked["revision"] = "0" * 40
    bad_components = dict(components)
    bad_components["legal_notices"] = False
    results = [
        expect_reject(
            "identity_label_mismatch",
            lambda: validate_identity(
                version, revision, created, bad_labels, baked, version_output,
                manifest,
            ),
        ),
        expect_reject(
            "identity_baked_mismatch",
            lambda: validate_identity(
                version, revision, created, labels, bad_baked, version_output,
                manifest,
            ),
        ),
        expect_reject(
            "missing_required_component",
            lambda: validate_required_components(bad_components),
        ),
    ]
    if not all(item["ok"] for item in results):
        raise DryRunError(
            "negative tests did not all reject: "
            + json.dumps([item for item in results if not item["ok"]])
        )
    return results


def write_checksums(out_dir: Path) -> Path:
    files = sorted(
        path for path in out_dir.iterdir()
        if path.is_file() and path.name != CHECKSUMS_FILE
    )
    lines = [f"{sha256_file(path)}  {path.name}" for path in files]
    target = out_dir / CHECKSUMS_FILE
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def ensure_records_only(out_dir: Path) -> None:
    forbidden = [
        path.name for path in out_dir.rglob("*")
        if path.is_file() and path.suffix in FORBIDDEN_RECORD_SUFFIXES
    ]
    if forbidden:
        raise DryRunError(f"forbidden model/artifact in records: {forbidden}")


def run_dry_run() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    meta = checkout_metadata()
    revision = meta["source_sha"]
    version = VERSION
    created = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_info = check_dockerfile_pins(DOCKERFILE)
    build_pins = parse_requirement_file(REPO / REQUIREMENTS_BUILD)
    serve_pins = parse_requirement_file(REPO / REQUIREMENTS_SERVE)
    compile_pins = parse_requirement_file(REPO / REQUIREMENTS_COMPILE)
    component_map = json.loads(COMPONENT_MAP.read_text(encoding="utf-8"))
    component_map_bytes = COMPONENT_MAP.read_bytes()

    print(f"building {IMAGE_TAG} at {revision} ({version})...")
    image_id, inspect = build_image(version, revision, created)
    config = inspect.get("Config") or {}
    labels = config.get("Labels") or {}
    env_names = check_image_env(config.get("Env") or [])
    default_user = config.get("User") or ""
    if default_user != "10001:10001":
        raise DryRunError(f"image default user is {default_user!r}")

    baked = read_baked_identity(image_id)
    version_output = get_version_output(image_id)
    cli = check_help_doctor_health(image_id)
    component_data = inspect_components(image_id)
    validate_required_components(component_data["components"])
    if component_data["uid"] != 10001 or component_data["gid"] != 10001:
        raise DryRunError(
            f"default runtime uid/gid is {component_data['uid']}:"
            f"{component_data['gid']}"
        )
    library = component_data["library"]
    if library["uid"] != 0 or library["gid"] != 0:
        raise DryRunError(f"packaged library is not root-owned: {library}")
    if int(library["mode"], 8) & 0o022:
        raise DryRunError(f"packaged library is group/world writable: {library}")
    launcher = component_data["launcher"]
    if int(launcher["mode"], 8) & 0o111 == 0:
        raise DryRunError(f"worker launcher is not executable: {launcher}")
    compile_env = check_compile_environment(image_id)
    compiler_identity = get_compiler_identity(image_id)
    hygiene = check_hygiene(image_id)
    legal = check_legal(component_data, component_map)

    apt_packages = apt_inventory(image_id)
    apt_text = "".join(
        f"{pkg['name']} {pkg['version']} {pkg['arch']}\n"
        for pkg in apt_packages
    )
    (OUT_DIR / APT_PACKAGES_FILE).write_text(apt_text, encoding="utf-8")
    serve_inv = python_inventory(image_id, SERVE_PYTHON)
    compile_inv = python_inventory(image_id, COMPILE_PYTHON)
    write_json(OUT_DIR / PY_SERVE_FILE, serve_inv)
    write_json(OUT_DIR / PY_COMPILE_FILE, compile_inv)
    serve_recon = reconcile_one(serve_pins, serve_inv)
    compile_recon = reconcile_one(compile_pins, compile_inv)
    if not serve_recon["ok"] or not compile_recon["ok"]:
        raise DryRunError(
            "Python environment does not match pins: "
            + json.dumps({"serve": serve_recon, "compile": compile_recon})
        )
    (OUT_DIR / COMPONENT_MAP_OUT).write_bytes(component_map_bytes)

    compile_summary = compile_fixture(image_id)
    write_json(OUT_DIR / COMPILE_SUMMARY_FILE, compile_summary)

    sbom = build_sbom(
        meta, version, image_id, revision, apt_packages, serve_inv,
        compile_inv, serve_pins, compile_pins,
        sha256_bytes(component_map_bytes),
    )
    sbom_path = OUT_DIR / SBOM_FILE
    write_json(sbom_path, sbom)
    sbom_validation = validate_sbom(sbom_path)
    reconciliation = {
        "schema_version": 1,
        "builder": {
            "requirements_file": REQUIREMENTS_BUILD,
            "sha256": sha256_file(REPO / REQUIREMENTS_BUILD),
            "pins": build_pins,
            "all_hash_pinned": True,
        },
        "serve": {
            "requirements_file": REQUIREMENTS_SERVE,
            "sha256": sha256_file(REPO / REQUIREMENTS_SERVE),
            **serve_recon,
        },
        "compile": {
            "requirements_file": REQUIREMENTS_COMPILE,
            "sha256": sha256_file(REPO / REQUIREMENTS_COMPILE),
            **compile_recon,
        },
        "sbom_validation": sbom_validation,
        "ok": True,
    }
    write_json(OUT_DIR / RECONCILIATION_FILE, reconciliation)

    floating_inputs = [
        "Ubuntu apt package versions are resolved at build time from the "
        "pinned base digest; exact installed versions are recorded in "
        "apt-packages.txt and gcc-version.txt. No byte-reproducibility claim.",
        "The builder pip comes from the Ubuntu python3-venv package; builder "
        "third-party Python packages are hash-pinned in requirements-build.txt.",
        "mlir-aie and llvm-aie are nightly wheels resolved from upstream "
        "release asset indexes by exact version and sha256 in "
        "requirements-compile.txt; upstream asset removal would fail the build.",
        "The build timestamp is recorded in the OCI created label and manifest "
        "built_at; the local image ID is daemon-specific and image_digest is "
        "null because nothing is published.",
        "PR test merge revisions are recorded separately from branch heads via "
        "checkout_kind, source_sha, branch_head_sha, pr_head_sha and "
        "pr_test_merge_sha.",
        "Unpinned packages visible in the finished Python environments are "
        "listed as extras in requirements-reconciliation.json.",
    ]
    manifest = {
        "schema_version": 1,
        "release_kind": "xdna1-release-dry-run",
        "image": IMAGE_TAG,
        "image_digest": None,
        "local_image_id": image_id,
        "published": False,
        "version": version,
        "tag": TAG,
        "stable": False,
        "channel": "release-candidate",
        "source_sha": revision,
        "source_short": revision[:12],
        "source_tree": meta["source_tree"],
        "checkout_kind": meta["checkout_kind"],
        "branch_head_sha": meta["branch_head_sha"],
        "pr_head_sha": meta["pr_head_sha"],
        "pr_base_sha": meta["pr_base_sha"],
        "pr_test_merge_sha": meta["pr_test_merge_sha"],
        "base_image": base_info["base_image"],
        "base_tag": base_info["base_tag"],
        "base_digest": base_info["base_digest"],
        "base_amd64_digest": base_info["base_amd64_digest"],
        "builder_requirements": REQUIREMENTS_BUILD,
        "builder_requirements_sha256": sha256_file(REPO / REQUIREMENTS_BUILD),
        "serve_requirements": REQUIREMENTS_SERVE,
        "serve_requirements_sha256": sha256_file(REPO / REQUIREMENTS_SERVE),
        "compile_requirements": REQUIREMENTS_COMPILE,
        "compile_requirements_sha256": sha256_file(
            REPO / REQUIREMENTS_COMPILE
        ),
        "recipe_id": "xdna1-bf16-v1",
        "recipe_config_sha256": compiler_identity["recipe_config_sha256"],
        "payload_sha256": compiler_identity["payload_sha256"],
        "toolchain": compiler_identity["toolchain"],
        "toolchain_identity": compiler_identity,
        "gcc_version": component_data["gcc_version"],
        "libhostpass_sha256": library["sha256"],
        "worker_launcher_sha256": launcher["sha256"],
        "apt_packages": APT_PACKAGES_FILE,
        "apt_packages_sha256": sha256_file(OUT_DIR / APT_PACKAGES_FILE),
        "python_serve_packages": PY_SERVE_FILE,
        "python_serve_packages_sha256": sha256_file(OUT_DIR / PY_SERVE_FILE),
        "python_compile_packages": PY_COMPILE_FILE,
        "python_compile_packages_sha256": sha256_file(
            OUT_DIR / PY_COMPILE_FILE
        ),
        "sbom": SBOM_FILE,
        "sbom_sha256": sha256_file(sbom_path),
        "requirements_reconciliation": RECONCILIATION_FILE,
        "requirements_reconciliation_sha256": sha256_file(
            OUT_DIR / RECONCILIATION_FILE
        ),
        "component_map": COMPONENT_MAP_OUT,
        "component_map_sha256": sha256_file(OUT_DIR / COMPONENT_MAP_OUT),
        "compile_summary": COMPILE_SUMMARY_FILE,
        "compile_summary_sha256": sha256_file(OUT_DIR / COMPILE_SUMMARY_FILE),
        "built_at": created,
        "builder": (
            "github-hosted runner"
            if os.environ.get("GITHUB_ACTIONS") == "true"
            else "local dry-run"
        ),
        "floating_inputs": floating_inputs,
        "distribution_review_gaps": component_map["distribution_review_gaps"],
        "applicable_notices": component_map["applicable_notices"],
    }
    validate_identity(
        version, revision, created, labels, baked, version_output, manifest
    )
    negative_tests = run_negative_tests(
        version, revision, created, labels, baked, version_output, manifest,
        component_data["components"],
    )
    sanity = {
        "schema_version": 1,
        "version": version,
        "source_sha": revision,
        "checkout_kind": meta["checkout_kind"],
        "identity": {
            "labels": labels,
            "baked": baked,
            "fxdna_version_output": version_output,
            "manifest_matches": True,
            "ok": True,
        },
        "image": {
            "local_image_id": image_id,
            "os": inspect.get("Os"),
            "architecture": inspect.get("Architecture"),
            "default_user": default_user,
            "uid": component_data["uid"],
            "gid": component_data["gid"],
            "env_names": env_names,
        },
        "cli": cli,
        "components": {
            "required": component_data["components"],
            "worker_import_error": component_data["worker_import_error"],
            "library": library,
            "launcher": launcher,
            "compile_environment": compile_env,
            "compiler_identity": compiler_identity,
            "gcc_version": component_data["gcc_version"],
            "legal": legal,
        },
        "hygiene": hygiene,
        "negative_tests": negative_tests,
        "sbom_validation": sbom_validation,
        "ok": True,
    }
    write_json(OUT_DIR / SANITY_SUMMARY_FILE, sanity)
    manifest["sanity_summary"] = SANITY_SUMMARY_FILE
    manifest["sanity_summary_sha256"] = sha256_file(
        OUT_DIR / SANITY_SUMMARY_FILE
    )
    validate_identity(
        version, revision, created, labels, baked, version_output, manifest
    )
    write_json(OUT_DIR / MANIFEST_FILE, manifest)
    ensure_records_only(OUT_DIR)
    write_checksums(OUT_DIR)
    print(
        f"dry run complete: image={image_id} version={version} "
        f"revision={revision} segments={compile_summary['artifact']['segments']}"
    )


def main() -> int:
    if len(sys.argv) > 1:
        print("usage: release_dry_run.py (takes no arguments)", file=sys.stderr)
        return 2
    try:
        run_dry_run()
    except DryRunError as exc:
        print(f"DRY RUN FAIL: {exc}", file=sys.stderr)
        return 1
    print("DRY RUN PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
