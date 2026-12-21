"""XDNA1 distribution evidence reconciliation (OPEN-08).

Pure helpers that map the finished image's actual OS/Python inventories,
bundled libraries/fixtures, project/derived files and notices to versioned
licence evidence. Produces a report and a publication gate; a valid SBOM is
never treated as redistribution approval.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASELINE_REL = "packaging/xdna1/distribution-review.json"
PROJECT_LICENSE_PATH = "/opt/fxdna/legal/LICENSE"
THIRD_PARTY_NOTICES_PATH = "/opt/fxdna/legal/THIRD_PARTY_NOTICES.md"
APACHE_LLVM_PATH = (
    "/opt/fxdna/legal/licenses/Apache-2.0-with-LLVM-exception.txt"
)
COMPONENT_MAP_PATH = "/opt/fxdna/legal/xdna1-component-map.json"
NOTICE_REPO_PATHS = {
    PROJECT_LICENSE_PATH: "LICENSE",
    THIRD_PARTY_NOTICES_PATH: "THIRD_PARTY_NOTICES.md",
    APACHE_LLVM_PATH: "licenses/Apache-2.0-with-LLVM-exception.txt",
    COMPONENT_MAP_PATH: "packaging/xdna1/component-map.json",
}

STRONG_COPYLEFT = frozenset(
    {"AGPL", "LGPL", "GPL", "MPL", "CDDL", "EPL"}
)
HINT_PATTERNS = (
    ("AGPL", re.compile(r"\bAGPL(?:-[0-9.]+)?\b", re.I)),
    ("LGPL", re.compile(r"\bLGPL(?:-[0-9.]+)?\b", re.I)),
    ("GPL", re.compile(r"\bGPL(?:-[0-9.]+)?\b", re.I)),
    ("MPL", re.compile(r"\bMPL(?:-[0-9.]+)?\b", re.I)),
    ("CDDL", re.compile(r"\bCDDL\b", re.I)),
    ("EPL", re.compile(r"\bEPL\b", re.I)),
    ("Apache", re.compile(r"\bApache(?:[ -]?2(?:\.0)?)?\b", re.I)),
    ("MIT", re.compile(r"\bMIT\b", re.I)),
    ("BSD", re.compile(r"\bBSD(?:-[0-9.]+)?\b", re.I)),
    ("ISC", re.compile(r"\bISC\b", re.I)),
    ("Zlib", re.compile(r"\bZlib\b", re.I)),
    ("PSF", re.compile(r"\bPSF\b|Python Software Foundation", re.I)),
    ("OpenSSL", re.compile(r"\bOpenSSL\b", re.I)),
)

PROJECT_SOURCE_MAP = {
    "kernels/unified_gen.py": "src/frigate_xdna/backends/xdna1/kernels/unified_gen.py",
    "kernels/aie/mm_bias_silu_bf16.cc": (
        "src/frigate_xdna/backends/xdna1/kernels/aie/mm_bias_silu_bf16.cc"
    ),
    "kernels/aie/mm_dx_bf16.cc": (
        "src/frigate_xdna/backends/xdna1/kernels/aie/mm_dx_bf16.cc"
    ),
    "kernels/aie/copy_hdr_i32.cc": (
        "src/frigate_xdna/backends/xdna1/kernels/aie/copy_hdr_i32.cc"
    ),
    "hostpass.c": "src/frigate_xdna/backends/xdna1/hostpass.c",
    "hostpass.py": "src/frigate_xdna/backends/xdna1/hostpass.py",
    "silu_sigtable.npy": "src/frigate_xdna/backends/xdna1/silu_sigtable.npy",
    "silu_sigtable_have.npy": (
        "src/frigate_xdna/backends/xdna1/silu_sigtable_have.npy"
    ),
}

DERIVED_KERNELS = (
    "kernels/unified_gen.py",
    "kernels/aie/mm_bias_silu_bf16.cc",
    "kernels/aie/mm_dx_bf16.cc",
)

LEGAL_FILE_MAP = (
    ("project_license", "LICENSE", PROJECT_LICENSE_PATH),
    ("third_party_notices", "THIRD_PARTY_NOTICES.md", THIRD_PARTY_NOTICES_PATH),
    (
        "apache_llvm_exception",
        "licenses/Apache-2.0-with-LLVM-exception.txt",
        APACHE_LLVM_PATH,
    ),
    (
        "component_map",
        "packaging/xdna1/component-map.json",
        COMPONENT_MAP_PATH,
    ),
)

INVENTORY_KEYS = ("apt_packages", "python_serve", "python_compile")
SOURCE_PACKAGE_ARM = "deb"
PYTHON_SCOPE = "python"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def license_hints(text: str) -> list[str]:
    found = [label for label, pattern in HINT_PATTERNS if pattern.search(text)]
    return sorted(found)


def strong_copyleft(hints) -> list[str]:
    return sorted({hint for hint in hints if hint in STRONG_COPYLEFT})


def canonical_apt_lines(apt_packages: list[dict]) -> list[str]:
    rows = [
        f"{pkg['name']} {pkg['version']} {pkg['arch']}\n"
        for pkg in apt_packages
    ]
    return sorted(rows)


def canonical_python_lines(inventory: dict) -> list[str]:
    rows = [
        f"{normalize_name(pkg['name'])}=={pkg['version']}\n"
        for pkg in inventory["packages"]
    ]
    return sorted(rows)


def fingerprint_lines(lines: list[str]) -> dict:
    text = "".join(lines)
    return {
        "count": len(lines),
        "sha256": sha256_bytes(text.encode("utf-8")),
    }


def inventory_fingerprints(apt_packages: list[dict],
                           serve_inv: dict, compile_inv: dict) -> dict:
    return {
        "apt_packages": fingerprint_lines(canonical_apt_lines(apt_packages)),
        "python_serve": fingerprint_lines(canonical_python_lines(serve_inv)),
        "python_compile": fingerprint_lines(canonical_python_lines(compile_inv)),
    }


def _payload_fingerprint(payload) -> dict:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    count = len(payload) if isinstance(payload, list) else None
    return {"count": count, "sha256": sha256_bytes(data)}


def _ubuntu_evidence_rows(packages: list[dict]) -> list[dict]:
    rows = []
    for rec in sorted(packages, key=lambda item: item["component"]):
        evidence = rec["licence_evidence"]
        rows.append({
            "component": rec["component"],
            "source_package": rec["source_package"],
            "source_version": rec["source_version"],
            "copyright_path": evidence.get("path"),
            "copyright_sha256": evidence.get("sha256"),
            "copyright_bytes": evidence.get("bytes"),
            "license_hints": evidence.get("license_hints", []),
            "mapped": rec["mapped"],
            "source_provision_required": rec["source_provision"].get("required"),
        })
    return rows


def _python_evidence_rows(packages: list[dict]) -> list[dict]:
    rows = []
    for rec in sorted(packages, key=lambda item: item["component"]):
        evidence = rec["licence_evidence"]
        rows.append({
            "component": rec["component"],
            "pin_status": rec["pin_status"],
            "licence": rec["licence"],
            "mapped": rec["mapped"],
            "metadata_path": evidence.get("metadata_path"),
            "metadata_sha256": evidence.get("metadata_sha256"),
            "license_expression": evidence.get("license_expression"),
            "license_field": evidence.get("license_field"),
            "license_classifiers": evidence.get("license_classifiers", []),
            "license_files": evidence.get("license_files", []),
            "license_hints": evidence.get("license_hints", []),
            "mapped_via": evidence.get("mapped_via"),
            "parent_package": evidence.get("parent_package"),
            "parent_metadata_sha256": evidence.get("parent_metadata_sha256"),
            "parent_license_files": evidence.get("parent_license_files", []),
            "notice_evidence": evidence.get("notice_evidence"),
            "notices": rec.get("notices", []),
            "source_provision": rec.get("source_provision", {}),
        })
    return rows


def _project_evidence_bundle(components: dict) -> dict:
    project = dict(components["project"])
    project.pop("release_version", None)
    return {
        "project": project,
        "derived_kernels": components["derived_kernels"],
        "bundled_libraries": components["bundled_libraries"],
        "bundled_fixtures": components["bundled_fixtures"],
    }


def evidence_fingerprints(components: dict) -> dict:
    project_bundle = _project_evidence_bundle(components)
    return {
        "ubuntu_packages": _payload_fingerprint(
            _ubuntu_evidence_rows(components["ubuntu_packages"])
        ),
        "python_serve": _payload_fingerprint(
            _python_evidence_rows(components["python_serve"])
        ),
        "python_compile": _payload_fingerprint(
            _python_evidence_rows(components["python_compile"])
        ),
        "project_bundled": _payload_fingerprint(project_bundle),
    }


def expected_sbom_refs(apt_packages: list[dict], serve_inv: dict,
                       compile_inv: dict) -> dict[str, str]:
    expected = {}
    for pkg in apt_packages:
        ref = f"deb:{pkg['name']}@{pkg['version']}/{pkg['arch']}"
        expected[ref] = "os-package"
    for env_name, inventory in (
        ("serve", serve_inv), ("compile", compile_inv),
    ):
        for pkg in inventory["packages"]:
            normalized = normalize_name(pkg["name"])
            ref = f"pypi:{env_name}:{normalized}@{pkg['version']}"
            expected[ref] = f"python-{env_name}"
    return expected


def reconcile_sbom(sbom: dict, apt_packages: list[dict],
                   serve_inv: dict, compile_inv: dict) -> dict:
    expected = expected_sbom_refs(apt_packages, serve_inv, compile_inv)
    actual_refs = [comp.get("bom-ref") for comp in sbom.get("components", [])]
    seen = set()
    duplicates = set()
    for ref in actual_refs:
        if ref in seen:
            duplicates.add(ref)
        if ref is not None:
            seen.add(ref)
    actual = {ref for ref in actual_refs if ref is not None}
    missing = sorted(set(expected) - actual)
    extra = sorted(actual - set(expected))
    return {
        "ok": not missing and not extra and not duplicates,
        "expected_count": len(expected),
        "sbom_count": len(actual_refs),
        "missing": missing,
        "extra": extra,
        "duplicates": sorted(duplicates),
        "counts": {
            "os_packages": len(apt_packages),
            "python_serve": len(serve_inv["packages"]),
            "python_compile": len(compile_inv["packages"]),
        },
    }


def _legal_notice_checks(project_evidence: dict) -> tuple[dict, list[dict]]:
    checks = {}
    unresolved = []
    legal = project_evidence.get("legal_files", {})
    for key, repo_rel, image_path in LEGAL_FILE_MAP:
        repo_bytes = (REPO / repo_rel).read_bytes()
        repo_sha = sha256_bytes(repo_bytes)
        image = legal.get(key) or {}
        image_sha = image.get("sha256")
        match = image_sha == repo_sha
        checks[key] = {
            "repo_path": repo_rel,
            "image_path": image_path,
            "sha256": repo_sha,
            "image_sha256": image_sha,
            "present": bool(image.get("path")),
            "match": match,
        }
        if not match:
            unresolved.append({
                "component": f"notice:{image_path}",
                "issue": "required legal notice missing or differs from reviewed text",
                "evidence_needed": (
                    f"ship {repo_rel} at {image_path} matching repo sha256 {repo_sha}"
                ),
            })
    return checks, unresolved


def _project_records(inputs: dict, unresolved: list[dict]) -> dict:
    project_evidence = inputs["project_evidence"]
    source_files = project_evidence.get("source_files", {})
    source_checks = []
    for image_rel, repo_rel in PROJECT_SOURCE_MAP.items():
        repo_sha = sha256_bytes((REPO / repo_rel).read_bytes())
        image = source_files.get(image_rel) or {}
        image_sha = image.get("sha256")
        match = image_sha == repo_sha
        source_checks.append({
            "image_member": image_rel,
            "repo_path": repo_rel,
            "image_path": image.get("path"),
            "image_sha256": image_sha,
            "repo_sha256": repo_sha,
            "match": match,
        })
        if not match:
            unresolved.append({
                "component": f"project:{image_rel}",
                "issue": (
                    "installed project/derived file missing or differs from source"
                ),
                "evidence_needed": (
                    f"installed wheel file {image_rel} matching {repo_rel} "
                    f"sha256 {repo_sha}"
                ),
            })
    derived_checks = [
        item for item in source_checks
        if item["image_member"] in DERIVED_KERNELS
    ]
    component_data = inputs.get("component_data", {})
    library = component_data.get("library", {})
    launcher = component_data.get("launcher", {})
    component_map = inputs["component_map"]
    derived_entry = next(
        (
            comp for comp in component_map.get("components", [])
            if comp.get("id") == "derived-kernels"
        ),
        {},
    )
    derived_notice = derived_entry.get("notice", APACHE_LLVM_PATH)
    project = {
        "component": "project:frigate-xdna",
        "name": "frigate-xdna",
        "release_version": inputs["version"],
        "installed_package_version": _installed_project_version(inputs),
        "licence": "MIT",
        "licence_evidence": {
            "kind": "installed-project-license",
            "repo_path": "LICENSE",
            "image_path": PROJECT_LICENSE_PATH,
            "sha256": sha256_bytes((REPO / "LICENSE").read_bytes()),
        },
        "notices": [
            PROJECT_LICENSE_PATH,
            THIRD_PARTY_NOTICES_PATH,
        ],
        "source_provision": {
            "required": False,
            "requirement": "MIT copyright and permission notice inclusion",
            "how_met": (
                "LICENSE text is shipped at /opt/fxdna/legal/LICENSE and "
                "project source is present in the repository and installed wheel."
            ),
        },
        "mapped": all(item["match"] for item in source_checks),
    }
    derived = {
        "component": "derived:mlir-aie-kernels",
        "name": "mlir-aie-derived kernel sources",
        "licence": "Apache-2.0 WITH LLVM-exception",
        "files": derived_checks,
        "notice": derived_notice,
        "source_provision": {
            "required": False,
            "requirement": (
                "Apache-2.0 notice/license retention; source files included"
            ),
            "how_met": (
                "Derived source files ship in the installed wheel and repository; "
                "Apache-2.0 WITH LLVM-exception text and THIRD_PARTY_NOTICES.md "
                "ship under /opt/fxdna/legal."
            ),
        },
        "mapped": all(item["match"] for item in derived_checks),
    }
    bundled = [
        {
            "component": "file:libhostpass.so",
            "kind": "project-built-shared-library",
            "owner_component": project["component"],
            "path": library.get("path"),
            "sha256": library.get("sha256"),
            "uid": library.get("uid"),
            "gid": library.get("gid"),
            "mode": library.get("mode"),
            "licence_evidence": project["licence_evidence"],
        },
        {
            "component": "file:fxdna-worker-xdna1",
            "kind": "project-worker-launcher",
            "owner_component": project["component"],
            "path": launcher.get("path"),
            "sha256": launcher.get("sha256"),
            "uid": launcher.get("uid"),
            "gid": launcher.get("gid"),
            "mode": launcher.get("mode"),
            "licence_evidence": project["licence_evidence"],
        },
    ]
    return {
        "project": project,
        "derived_kernels": derived,
        "source_files": source_checks,
        "bundled_libraries": bundled,
    }


def _installed_project_version(inputs: dict) -> str | None:
    for inventory in (
        inputs["serve_inv"], inputs["compile_inv"],
    ):
        for pkg in inventory["packages"]:
            if normalize_name(pkg["name"]) == "frigate-xdna":
                return pkg["version"]
    return None


def _make_ubuntu_record(pkg: dict, row: dict) -> tuple[dict, dict | None,
                                                       list[dict],
                                                       dict | None]:
    name = pkg["name"]
    version = pkg["version"]
    arch = pkg["arch"]
    comp_id = f"deb:{name}@{version}/{arch}"
    copyright_path = row.get("path", f"/usr/share/doc/{name}/copyright")
    copyright_sha = row.get("sha256")
    hints = row.get("license_hints", [])
    source_package = pkg.get("source_package") or name
    source_version = pkg.get("source_version") or version
    mapped = bool(copyright_sha)
    strong = strong_copyleft(hints)
    source_provision = {
        "required": bool(strong),
        "licence_hints": strong,
        "requirement": (
            "corresponding source availability/offer for copyleft terms"
            if strong else "none identified from installed copyright hints"
        ),
        "how_met": (
            f"Exact Ubuntu source package reference recorded: "
            f"{source_package}={source_version}; source not embedded in "
            "image; maintainer distribution approval must confirm source "
            "availability/offer."
            if strong else "not applicable"
        ),
    }
    record = {
        "component": comp_id,
        "name": name,
        "version": version,
        "architecture": arch,
        "source_package": source_package,
        "source_version": source_version,
        "group": (
            "xrt" if name.startswith(("libxrt", "python3-xrt")) else "ubuntu"
        ),
        "licence_evidence": {
            "kind": "installed-ubuntu-copyright",
            "path": copyright_path,
            "sha256": copyright_sha,
            "bytes": row.get("bytes"),
            "license_hints": hints,
        },
        "notices": [copyright_path] if mapped else [],
        "mapped": mapped,
        "source_provision": source_provision,
    }
    source_req = None
    if strong:
        source_req = {
            "component": comp_id,
            "name": name,
            "version": version,
            "source_package": source_package,
            "source_version": source_version,
            "licence_hints": strong,
            "requirement": source_provision["requirement"],
            "how_met": source_provision["how_met"],
        }
    problem = None
    if not mapped:
        problem = {
            "component": comp_id,
            "issue": "installed copyright/licence text missing",
            "evidence_needed": (
                f"{copyright_path} or equivalent licence evidence for "
                f"{name}@{version}"
            ),
        }
    libs = [{
        "component": f"file:{lib.get('path')}",
        "kind": "ubuntu-package-library",
        "owner_component": comp_id,
        "path": lib.get("path"),
        "sha256": lib.get("sha256"),
        "bytes": lib.get("bytes"),
    } for lib in row.get("owned_library_files", [])]
    return record, source_req, libs, problem


def _map_ubuntu(inputs: dict) -> tuple[list[dict], list[dict], list[dict],
                                        list[dict]]:
    license_rows = {
        row["package"]: row for row in inputs["apt_license"]
    }
    records = []
    source_requirements = []
    bundled_libraries = []
    unresolved = []
    for pkg in sorted(
        inputs["apt_packages"],
        key=lambda item: (item["name"], item["version"], item["arch"]),
    ):
        record, source_req, libs, problem = _make_ubuntu_record(
            pkg, license_rows.get(pkg["name"], {})
        )
        records.append(record)
        bundled_libraries.extend(libs)
        if source_req is not None:
            source_requirements.append(source_req)
        if problem is not None:
            unresolved.append(problem)
    return records, source_requirements, bundled_libraries, unresolved


def _python_override(component_map: dict, normalized: str) -> dict | None:
    for entry in component_map.get("components", []):
        if normalize_name(entry.get("name", "")) == normalized:
            return entry
    return None


def _python_license_text(evidence: dict) -> str:
    parts = [
        evidence.get("license_expression") or "",
        evidence.get("license_field") or "",
        " ".join(evidence.get("license_classifiers") or []),
    ]
    return " ".join(part for part in parts if part)


def _map_python(python_records: dict, env_records: dict,
                unresolved: list[dict]) -> list[dict]:
    records = []
    for pkg in sorted(
        env_records["packages"], key=lambda item: normalize_name(item["name"])
    ):
        normalized = normalize_name(pkg["name"])
        version = pkg["version"]
        comp_id = f"pypi:{env_records['environment']}:{normalized}@{version}"
        evidence = python_records.get(normalized, {})
        if normalized == "frigate-xdna":
            record = _project_python_record(comp_id, pkg)
            records.append(record)
            continue
        record = _regular_python_record(
            comp_id, pkg, evidence, python_records, env_records, normalized,
            unresolved,
        )
        records.append(record)
    return records


def _project_python_record(comp_id: str, pkg: dict) -> dict:
    return {
        "component": comp_id,
        "name": pkg["name"],
        "version": pkg["version"],
        "environment": None,
        "pin_status": "unpinned",
        "licence": "MIT",
        "licence_evidence": {
            "kind": "project-license",
            "repo_path": "LICENSE",
            "image_path": PROJECT_LICENSE_PATH,
            "sha256": sha256_bytes((REPO / "LICENSE").read_bytes()),
        },
        "notices": [
            PROJECT_LICENSE_PATH,
            THIRD_PARTY_NOTICES_PATH,
        ],
        "source_provision": {
            "required": False,
            "requirement": "MIT notice inclusion",
            "how_met": "Project LICENSE ships in /opt/fxdna/legal/LICENSE.",
        },
        "mapped": True,
    }


def _python_notice_evidence(path: str | None) -> dict | None:
    if not path:
        return None
    repo_rel = NOTICE_REPO_PATHS.get(path)
    if not repo_rel:
        return None
    return {
        "path": path,
        "repo_path": repo_rel,
        "sha256": sha256_bytes((REPO / repo_rel).read_bytes()),
    }


def _python_override_evidence(override: dict | None, python_records: dict,
                              has_direct: bool) -> tuple[dict | None, bool]:
    if has_direct or not override:
        return None, False
    if override.get("bundled_in"):
        parent = python_records.get(
            normalize_name(override["bundled_in"]), {}
        )
        return parent, True
    if override.get("notice") or override.get("licence"):
        return None, True
    return None, False


def _python_source_provision(name: str, version: str, hints: list[str]) -> dict:
    strong = strong_copyleft(hints)
    return {
        "required": bool(strong),
        "licence_hints": strong,
        "requirement": (
            "corresponding source availability/offer for copyleft terms"
            if strong else "none identified from installed wheel evidence"
        ),
        "how_met": (
            f"Pinned wheel version recorded ({name}=={version}); upstream "
            "source not embedded in image; maintainer distribution approval "
            "must confirm corresponding source availability/offer."
            if strong else "not applicable"
        ),
    }


def _python_mapped_via(has_direct: bool, static_override: bool,
                       override: dict | None) -> str:
    if has_direct:
        return "direct"
    if not static_override:
        return "direct"
    if (override or {}).get("bundled_in"):
        return "bundled-parent-wheel"
    return "component-map-notice"


def _python_licence_value(evidence: dict, override: dict | None) -> str | None:
    direct = evidence.get("license_expression") or evidence.get("license_field")
    if direct:
        return direct
    classifiers = evidence.get("license_classifiers") or []
    if classifiers:
        return classifiers[0]
    return (override or {}).get("licence")


def _python_notice_paths(evidence: dict, override: dict | None) -> list[str]:
    paths = [
        item["path"] for item in (evidence.get("license_files") or [])
        if item.get("path")
    ]
    if override and override.get("notice"):
        paths.append(override["notice"])
    return sorted(set(paths))


def _python_evidence_payload(evidence: dict, override: dict | None,
                             parent: dict | None, has_direct: bool,
                             static_override: bool, hints: list[str]) -> dict:
    return {
        "kind": "installed-wheel-metadata-and-files",
        "metadata_path": evidence.get("metadata_path"),
        "metadata_sha256": evidence.get("metadata_sha256"),
        "license_expression": evidence.get("license_expression"),
        "license_field": evidence.get("license_field"),
        "license_classifiers": evidence.get("license_classifiers") or [],
        "license_files": evidence.get("license_files") or [],
        "license_hints": hints,
        "mapped_via": _python_mapped_via(
            has_direct, static_override, override
        ),
        "parent_package": (override or {}).get("bundled_in"),
        "parent_metadata_path": (parent or {}).get("metadata_path"),
        "parent_metadata_sha256": (parent or {}).get("metadata_sha256"),
        "parent_license_files": (parent or {}).get("license_files", []),
        "notice_evidence": _python_notice_evidence(
            (override or {}).get("notice")
        ),
    }


def _regular_python_record(comp_id: str, pkg: dict, evidence: dict,
                           python_records: dict, env_records: dict,
                           normalized: str, unresolved: list[dict]) -> dict:
    license_expression = evidence.get("license_expression")
    license_field = evidence.get("license_field")
    classifiers = evidence.get("license_classifiers") or []
    license_files = evidence.get("license_files") or []
    native_files = evidence.get("native_files") or []
    override = _python_override(env_records["component_map"], normalized)
    has_direct = bool(license_expression or license_field
                      or classifiers or license_files)
    parent, static_override = _python_override_evidence(
        override, python_records, has_direct
    )
    mapped = has_direct or static_override
    hints = license_hints(_python_license_text(evidence))
    record = {
        "component": comp_id,
        "name": pkg["name"],
        "version": pkg["version"],
        "environment": env_records["environment"],
        "pin_status": (
            "pinned" if normalized in env_records["pins"] else "unpinned"
        ),
        "licence": _python_licence_value(evidence, override),
        "licence_evidence": _python_evidence_payload(
            evidence, override, parent, has_direct, static_override, hints
        ),
        "notices": _python_notice_paths(evidence, override),
        "native_file_count": len(native_files),
        "source_provision": _python_source_provision(
            pkg["name"], pkg["version"], hints
        ),
        "mapped": mapped,
    }
    record["native_files"] = native_files
    if not mapped:
        unresolved.append({
            "component": comp_id,
            "issue": "no installed licence metadata or licence file found",
            "evidence_needed": (
                f"licence text or upstream licence evidence for "
                f"{pkg['name']}=={pkg['version']}"
            ),
        })
    return record


def _map_python_env(inputs: dict, env_name: str, inventory: dict,
                    evidence: dict, pins: dict) -> tuple[list[dict],
                                                          list[dict],
                                                          list[dict],
                                                          list[dict]]:
    python_records = {
        normalize_name(item["name"]): item
        for item in evidence.get("packages", [])
    }
    env_records = {
        "environment": env_name,
        "packages": inventory["packages"],
        "pins": pins,
        "component_map": inputs["component_map"],
    }
    unresolved = []
    records = _map_python(python_records, env_records, unresolved)
    source_requirements = []
    bundled_libraries = []
    for record in records:
        source = record.get("source_provision", {})
        if source.get("required"):
            source_requirements.append({
                "component": record["component"],
                "name": record["name"],
                "version": record["version"],
                "environment": env_name,
                "licence_hints": source.get("licence_hints", []),
                "requirement": source.get("requirement"),
                "how_met": source.get("how_met"),
            })
        for native in record.get("native_files", []):
            bundled_libraries.append({
                "component": f"file:{native.get('path')}",
                "kind": f"python-{env_name}-native-library",
                "owner_component": record["component"],
                "path": native.get("path"),
                "sha256": native.get("sha256"),
                "bytes": native.get("bytes"),
            })
        record.pop("native_files", None)
    return records, source_requirements, bundled_libraries, unresolved


def _map_fixtures(inputs: dict, python_records: list[dict]) -> tuple[dict,
                                                                     list[dict]]:
    unresolved = []
    project_evidence = inputs["project_evidence"]
    fixtures = project_evidence.get("fixtures", {})
    by_package = fixtures.get("by_package", {})
    owner_refs = []
    for pkg_name in sorted(by_package):
        normalized = normalize_name(pkg_name)
        matches = [
            rec for rec in python_records
            if normalize_name(rec["name"]) == normalized
        ]
        if not matches:
            unresolved.append({
                "component": f"fixture:{pkg_name}",
                "issue": "bundled model fixture owner package not mapped",
                "evidence_needed": (
                    f"licence evidence for fixture-owning package {pkg_name}"
                ),
            })
            continue
        for match in matches:
            owner_refs.append({
                "package": match["name"],
                "version": match["version"],
                "environment": match["environment"],
                "component": match["component"],
                "count": by_package[pkg_name].get("count", 0),
                "licence_evidence": match["licence_evidence"],
            })
    return {
        "count": fixtures.get("count", 0),
        "manifest_sha256": fixtures.get("manifest_sha256"),
        "by_package": by_package,
        "owners": owner_refs,
    }, unresolved


def _baseline_drift(report: dict, baseline: dict | None,
                    component_map_sha: str) -> list[str]:
    if not baseline:
        return ["missing reviewed inventory baseline"]
    drift = []
    expected = baseline.get("inventory_fingerprints", {})
    actual = report["inventory_fingerprints"]
    for key in INVENTORY_KEYS:
        if expected.get(key) != actual.get(key):
            drift.append(f"inventory drift: {key}")
    if baseline.get("reviewed_component_map_sha256") != component_map_sha:
        drift.append("reviewed component map changed")
    reviewed_notices = baseline.get("reviewed_notice_sha256", {})
    for key, check in report["notice_checks"].items():
        if reviewed_notices.get(key) != check["sha256"]:
            drift.append(f"notice text drift: {key}")
    expected_evidence = baseline.get("evidence_fingerprints", {})
    actual_evidence = report.get("evidence_fingerprints", {})
    for key in sorted(actual_evidence):
        if expected_evidence.get(key) != actual_evidence.get(key):
            drift.append(f"package evidence drift: {key}")
    return drift


def _blocked_reasons(report: dict, drift: list[str]) -> list[str]:
    blocked = []
    if report["unresolved_items"]:
        blocked.append(
            f"{len(report['unresolved_items'])} unresolved distribution item(s)"
        )
    if not report["sbom_reconciliation"]["ok"]:
        blocked.append("SBOM does not reconcile with actual inventories")
    if drift:
        blocked.append("unreviewed package/evidence drift")
    return blocked


def _evaluate_gate(report: dict, baseline: dict | None,
                   component_map_sha: str) -> dict:
    drift = _baseline_drift(report, baseline, component_map_sha)
    blocked = _blocked_reasons(report, drift)
    return {
        "available": not blocked,
        "baseline_file": BASELINE_REL,
        "baseline_review_status": (baseline or {}).get("review_status"),
        "blocked_reasons": blocked,
        "drift": drift,
        "unresolved_count": len(report["unresolved_items"]),
        "note": (
            "A valid SBOM is not redistribution approval; candidate dispatch "
            "still requires the protected environment approval."
        ),
    }


def build_distribution_evidence(inputs: dict) -> dict:
    unresolved: list[dict] = []
    notice_checks, notice_unresolved = _legal_notice_checks(
        inputs["project_evidence"]
    )
    unresolved.extend(notice_unresolved)
    project_data = _project_records(inputs, unresolved)
    ubuntu_records, ubuntu_sources, ubuntu_libs, ubuntu_unresolved = (
        _map_ubuntu(inputs)
    )
    unresolved.extend(ubuntu_unresolved)
    serve_records, serve_sources, serve_libs, serve_unresolved = (
        _map_python_env(
            inputs, "serve", inputs["serve_inv"], inputs["serve_evidence"],
            inputs["serve_pins"],
        )
    )
    compile_records, compile_sources, compile_libs, compile_unresolved = (
        _map_python_env(
            inputs, "compile", inputs["compile_inv"],
            inputs["compile_evidence"], inputs["compile_pins"],
        )
    )
    unresolved.extend(serve_unresolved)
    unresolved.extend(compile_unresolved)
    all_python = serve_records + compile_records
    fixtures, fixture_unresolved = _map_fixtures(inputs, all_python)
    unresolved.extend(fixture_unresolved)
    if inputs.get("hygiene", {}).get("unexpected_models"):
        unresolved.append({
            "component": "fixtures:unexpected-models",
            "issue": "unexpected model files present",
            "evidence_needed": "remove unexpected model bytes from image",
        })
    sbom_recon = reconcile_sbom(
        inputs["sbom"], inputs["apt_packages"], inputs["serve_inv"],
        inputs["compile_inv"],
    )
    if not sbom_recon["ok"]:
        unresolved.append({
            "component": "sbom:inventory-reconciliation",
            "issue": "SBOM components do not exactly match image inventories",
            "evidence_needed": (
                "regenerate SBOM and distribution evidence from the finished image"
            ),
        })
    source_requirements = [
        {
            "component": "project:frigate-xdna",
            "requirement": "MIT notice inclusion",
            "how_met": (
                "LICENSE text shipped at /opt/fxdna/legal/LICENSE; source "
                "included in repository and installed wheel."
            ),
        },
        {
            "component": "derived:mlir-aie-kernels",
            "requirement": "Apache-2.0 license/notice retention; source included",
            "how_met": (
                "Derived source files ship in the installed wheel; Apache text "
                "and THIRD_PARTY_NOTICES.md ship under /opt/fxdna/legal."
            ),
        },
    ]
    source_requirements.extend(ubuntu_sources)
    source_requirements.extend(serve_sources)
    source_requirements.extend(compile_sources)
    component_map = inputs["component_map"]
    component_map_sha = inputs["component_map_sha256"]
    report = {
        "schema_version": 1,
        "version": inputs["version"],
        "source_sha": inputs["revision"],
        "image_id": inputs["image_id"],
        "checkout_kind": inputs["checkout_kind"],
        "inventory_fingerprints": inventory_fingerprints(
            inputs["apt_packages"], inputs["serve_inv"], inputs["compile_inv"]
        ),
        "notice_checks": notice_checks,
        "components": {
            "project": project_data["project"],
            "derived_kernels": project_data["derived_kernels"],
            "ubuntu_packages": ubuntu_records,
            "python_serve": serve_records,
            "python_compile": compile_records,
            "bundled_libraries": (
                project_data["bundled_libraries"]
                + ubuntu_libs + serve_libs + compile_libs
            ),
            "bundled_fixtures": fixtures,
        },
        "sbom_reconciliation": sbom_recon,
        "source_provision_requirements": source_requirements,
        "unresolved_items": unresolved,
        "applicable_notices": component_map.get("applicable_notices", []),
        "distribution_review_gaps": component_map.get(
            "distribution_review_gaps", []
        ),
    }
    report["evidence_fingerprints"] = evidence_fingerprints(
        report["components"]
    )
    report["publication_gate"] = _evaluate_gate(
        report, inputs.get("review_baseline"), component_map_sha
    )
    report["component_map_sha256"] = component_map_sha
    return report
