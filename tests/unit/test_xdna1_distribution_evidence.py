"""Hardware-free tests for XDNA1 distribution evidence reconciliation."""

import hashlib
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "xdna1"))
import distribution_evidence as de  # noqa: E402


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_record(rel: str) -> dict:
    data = (REPO / rel).read_bytes()
    return {"path": f"/image/{rel}", "sha256": sha_bytes(data),
            "bytes": len(data)}


def base_inputs():
    component_map = json.loads(
        (REPO / "packaging/xdna1/component-map.json").read_text()
    )
    component_map_bytes = (REPO / "packaging/xdna1/component-map.json").read_bytes()
    apt = [
        {"name": "libc6", "version": "2.41-1", "arch": "amd64",
         "source_package": "glibc", "source_version": "2.41-1"},
        {"name": "libxrt2", "version": "1:2.21.75+dfsg-4", "arch": "amd64",
         "source_package": "xrt", "source_version": "1:2.21.75+dfsg-4"},
    ]
    apt_license = [
        {"package": "libc6", "path": "/usr/share/doc/libc6/copyright",
         "sha256": "a" * 64, "bytes": 10, "license_hints": ["LGPL"],
         "owned_library_files": []},
        {"package": "libxrt2", "path": "/usr/share/doc/libxrt2/copyright",
         "sha256": "b" * 64, "bytes": 10, "license_hints": ["Apache"],
         "owned_library_files": [
             {"path": "/usr/lib/libxrt.so.2", "sha256": "c" * 64,
              "bytes": 5}
         ]},
    ]
    serve = {"packages": [
        {"name": "frigate-xdna", "version": "0.1.0.dev0"},
        {"name": "onnx", "version": "1.23.0"},
    ]}
    compile_inv = {"packages": [
        {"name": "mlir-aie", "version": "1.4.6.dev116+g0b57a9b"},
        {"name": "eudsl-python-extras", "version": "0.1.0"},
    ]}
    serve_evidence = {"packages": [
        {"name": "onnx", "version": "1.23.0", "metadata_path": "/meta/onnx",
         "metadata_sha256": "d" * 64, "license_expression": "Apache-2.0",
         "license_field": None, "license_classifiers": [],
         "license_files": [{"path": "/lic/onnx", "sha256": "e" * 64,
                            "bytes": 3}],
         "native_files": [{"path": "/lib/onnx.so", "sha256": "f" * 64,
                           "bytes": 4}]},
    ]}
    compile_evidence = {"packages": [
        {"name": "mlir-aie", "version": "1.4.6.dev116+g0b57a9b",
         "metadata_path": "/meta/mlir", "metadata_sha256": "1" * 64,
         "license_expression": "Apache-2.0 WITH LLVM-exception",
         "license_field": None, "license_classifiers": [],
         "license_files": [{"path": "/lic/mlir", "sha256": "2" * 64,
                            "bytes": 3}], "native_files": []},
    ]}
    source_files = {}
    for image_rel, repo_rel in de.PROJECT_SOURCE_MAP.items():
        data = (REPO / repo_rel).read_bytes()
        source_files[image_rel] = {
            "path": f"/pkg/{image_rel}", "sha256": sha_bytes(data),
            "bytes": len(data),
        }
    legal_files = {}
    for key, repo_rel, image_path in de.LEGAL_FILE_MAP:
        data = (REPO / repo_rel).read_bytes()
        legal_files[key] = {"path": image_path, "sha256": sha_bytes(data),
                            "bytes": len(data)}
    project_evidence = {
        "source_files": source_files,
        "legal_files": legal_files,
        "fixtures": {
            "count": 2,
            "manifest_sha256": "3" * 64,
            "by_package": {"onnx": {"count": 2}},
        },
    }
    sbom = {
        "components": [
            {"bom-ref": f"deb:{pkg['name']}@{pkg['version']}/{pkg['arch']}"}
            for pkg in apt
        ] + [
            {"bom-ref": f"pypi:serve:{de.normalize_name(pkg['name'])}"
                        f"@{pkg['version']}"}
            for pkg in serve["packages"]
        ] + [
            {"bom-ref": f"pypi:compile:{de.normalize_name(pkg['name'])}"
                        f"@{pkg['version']}"}
            for pkg in compile_inv["packages"]
        ],
    }
    return {
        "version": "0.0.0-rc.0",
        "revision": "b" * 40,
        "image_id": "sha256:" + "a" * 64,
        "checkout_kind": "pull_request_test_merge",
        "component_map": component_map,
        "component_map_sha256": sha_bytes(component_map_bytes),
        "sbom": sbom,
        "apt_packages": apt,
        "serve_inv": serve,
        "compile_inv": compile_inv,
        "serve_pins": {"onnx": "1.23.0"},
        "compile_pins": {"mlir-aie": "1.4.6.dev116+g0b57a9b"},
        "apt_license": apt_license,
        "serve_evidence": serve_evidence,
        "compile_evidence": compile_evidence,
        "project_evidence": project_evidence,
        "component_data": {
            "library": {"path": "/libhostpass.so", "sha256": "4" * 64,
                        "uid": 0, "gid": 0, "mode": "0o755"},
            "launcher": {"path": "/fxdna-worker-xdna1", "sha256": "5" * 64,
                         "uid": 0, "gid": 0, "mode": "0o755"},
        },
        "hygiene": {"unexpected_models": []},
        "review_baseline": None,
    }


class TestInventoryAndSbom(unittest.TestCase):
    def test_fingerprints_depend_on_actual_inventory(self):
        inputs = base_inputs()
        first = de.inventory_fingerprints(
            inputs["apt_packages"], inputs["serve_inv"], inputs["compile_inv"]
        )
        self.assertEqual(first["apt_packages"]["count"], 2)
        self.assertEqual(first["python_serve"]["count"], 2)
        self.assertEqual(first["python_compile"]["count"], 2)
        changed = dict(inputs["serve_inv"])
        changed["packages"] = inputs["serve_inv"]["packages"] + [
            {"name": "pip", "version": "25.1.1"}
        ]
        second = de.inventory_fingerprints(
            inputs["apt_packages"], changed, inputs["compile_inv"]
        )
        self.assertNotEqual(
            first["python_serve"]["sha256"], second["python_serve"]["sha256"]
        )

    def test_sbom_reconciliation_detects_missing_extra_duplicate(self):
        inputs = base_inputs()
        good = de.reconcile_sbom(
            inputs["sbom"], inputs["apt_packages"], inputs["serve_inv"],
            inputs["compile_inv"],
        )
        self.assertTrue(good["ok"])
        bad = json.loads(json.dumps(inputs["sbom"]))
        bad["components"].pop()
        bad["components"].append({"bom-ref": "deb:extra@1/amd64"})
        result = de.reconcile_sbom(
            bad, inputs["apt_packages"], inputs["serve_inv"],
            inputs["compile_inv"],
        )
        self.assertFalse(result["ok"])
        self.assertTrue(result["missing"])
        self.assertEqual(result["extra"], ["deb:extra@1/amd64"])

    def test_apt_license_hints_and_names(self):
        hints = de.license_hints("GPL-3+ and LGPL-2.1 and MIT")
        self.assertIn("GPL", hints)
        self.assertIn("LGPL", hints)
        self.assertEqual(de.strong_copyleft(hints), ["GPL", "LGPL"])
        self.assertEqual(de.normalize_name("typing_extensions"),
                         "typing-extensions")


class TestEvidenceReconciliation(unittest.TestCase):
    def test_full_reconciliation_maps_sources_and_libraries(self):
        report = de.build_distribution_evidence(base_inputs())
        self.assertTrue(report["sbom_reconciliation"]["ok"])
        self.assertEqual(report["unresolved_items"], [])
        self.assertTrue(report["notice_checks"]["project_license"]["match"])
        self.assertEqual(
            {item["name"] for item in report["components"]["ubuntu_packages"]},
            {"libc6", "libxrt2"},
        )
        self.assertTrue(
            report["components"]["derived_kernels"]["mapped"]
        )
        self.assertTrue(any(
            item["component"] == "deb:libc6@2.41-1/amd64"
            and item["source_package"] == "glibc"
            for item in report["source_provision_requirements"]
        ))
        libraries = report["components"]["bundled_libraries"]
        self.assertTrue(any(
            item["owner_component"] == "deb:libxrt2@1:2.21.75+dfsg-4/amd64"
            for item in libraries
        ))
        self.assertTrue(any(
            item["owner_component"] == "pypi:serve:onnx@1.23.0"
            for item in libraries
        ))

    def test_missing_evidence_is_unresolved_by_component(self):
        inputs = base_inputs()
        inputs["apt_license"][0]["sha256"] = None
        inputs["serve_evidence"]["packages"][0]["license_expression"] = None
        inputs["serve_evidence"]["packages"][0]["license_files"] = []
        inputs["serve_evidence"]["packages"][0]["license_field"] = None
        report = de.build_distribution_evidence(inputs)
        unresolved = {
            item["component"]: item for item in report["unresolved_items"]
        }
        self.assertIn("deb:libc6@2.41-1/amd64", unresolved)
        self.assertIn("pypi:serve:onnx@1.23.0", unresolved)
        self.assertIn("evidence_needed", unresolved["deb:libc6@2.41-1/amd64"])
        self.assertFalse(report["publication_gate"]["available"])

    def test_missing_project_license_and_derived_mismatch_block(self):
        inputs = base_inputs()
        inputs["project_evidence"]["legal_files"]["project_license"] = {
            "path": None, "sha256": None, "bytes": None
        }
        inputs["project_evidence"]["source_files"]["kernels/unified_gen.py"][
            "sha256"
        ] = "0" * 64
        report = de.build_distribution_evidence(inputs)
        components = {item["component"] for item in report["unresolved_items"]}
        self.assertIn("notice:/opt/fxdna/legal/LICENSE", components)
        self.assertIn("project:kernels/unified_gen.py", components)
        self.assertFalse(report["publication_gate"]["available"])

    def test_eudsl_bundled_override_maps_to_mlir_aie(self):
        report = de.build_distribution_evidence(base_inputs())
        compile_records = {
            item["name"]: item for item in report["components"]["python_compile"]
        }
        record = compile_records["eudsl-python-extras"]
        self.assertTrue(record["mapped"])
        evidence = record["licence_evidence"]
        self.assertEqual(evidence["mapped_via"], "bundled-parent-wheel")
        self.assertEqual(evidence["parent_package"], "mlir-aie")
        self.assertEqual(evidence["parent_metadata_sha256"], "1" * 64)

    def test_component_map_notice_maps_wheel_without_installed_license(self):
        inputs = base_inputs()
        inputs["compile_inv"]["packages"].append(
            {"name": "llvm-aie", "version": "22.0.0.2026120415+f09f544d"}
        )
        inputs["compile_evidence"]["packages"].append({
            "name": "llvm-aie", "version": "22.0.0.2026120415+f09f544d",
            "metadata_path": "/meta/llvm", "metadata_sha256": "6" * 64,
            "license_expression": None, "license_field": None,
            "license_classifiers": [], "license_files": [],
            "native_files": [],
        })
        inputs["sbom"]["components"].append({
            "bom-ref": "pypi:compile:llvm-aie@22.0.0.2026120415+f09f544d"
        })
        report = de.build_distribution_evidence(inputs)
        records = {
            item["name"]: item for item in report["components"]["python_compile"]
        }
        record = records["llvm-aie"]
        self.assertTrue(record["mapped"])
        self.assertEqual(
            record["licence_evidence"]["mapped_via"], "component-map-notice"
        )
        self.assertEqual(
            record["licence_evidence"]["metadata_sha256"], "6" * 64
        )
        self.assertEqual(
            record["licence_evidence"]["notice_evidence"]["sha256"],
            report["notice_checks"]["apache_llvm_exception"]["sha256"],
        )
        self.assertEqual(report["unresolved_items"], [])

    def test_gate_accepts_matching_baseline_and_rejects_drift(self):
        inputs = base_inputs()
        report = de.build_distribution_evidence(inputs)
        baseline = {
            "review_status": "engineering_evidence_reviewed",
            "inventory_fingerprints": report["inventory_fingerprints"],
            "reviewed_component_map_sha256": report["component_map_sha256"],
            "reviewed_notice_sha256": {
                key: check["sha256"]
                for key, check in report["notice_checks"].items()
            },
            "evidence_fingerprints": report["evidence_fingerprints"],
        }
        inputs["review_baseline"] = baseline
        accepted = de.build_distribution_evidence(inputs)
        self.assertTrue(accepted["publication_gate"]["available"])
        drifted = base_inputs()
        drifted["review_baseline"] = baseline
        drifted["apt_packages"][0]["version"] = "2.42-1"
        drift_report = de.build_distribution_evidence(drifted)
        self.assertFalse(drift_report["publication_gate"]["available"])
        self.assertTrue(drift_report["publication_gate"]["drift"])

    def test_project_fingerprint_ignores_candidate_version(self):
        rehearsal = base_inputs()
        candidate = base_inputs()
        candidate["version"] = "0.1.0-rc.1"
        first = de.build_distribution_evidence(rehearsal)
        second = de.build_distribution_evidence(candidate)
        self.assertEqual(
            first["evidence_fingerprints"]["project_bundled"],
            second["evidence_fingerprints"]["project_bundled"],
        )
        self.assertNotEqual(
            first["components"]["project"]["release_version"],
            second["components"]["project"]["release_version"],
        )

    def test_gate_rejects_evidence_hash_or_source_ref_change(self):
        inputs = base_inputs()
        report = de.build_distribution_evidence(inputs)
        baseline = {
            "review_status": "engineering_evidence_reviewed",
            "inventory_fingerprints": report["inventory_fingerprints"],
            "reviewed_component_map_sha256": report["component_map_sha256"],
            "reviewed_notice_sha256": {
                key: check["sha256"]
                for key, check in report["notice_checks"].items()
            },
            "evidence_fingerprints": report["evidence_fingerprints"],
        }
        inputs["review_baseline"] = baseline
        self.assertTrue(
            de.build_distribution_evidence(inputs)["publication_gate"]["available"]
        )
        cases = [
            ("copyright", lambda i: i["apt_license"][0].__setitem__(
                "sha256", "9" * 64)),
            ("source", lambda i: i["apt_packages"][0].__setitem__(
                "source_version", "9.9")),
            ("metadata", lambda i: i["serve_evidence"]["packages"][0].__setitem__(
                "metadata_sha256", "9" * 64)),
            ("license_file", lambda i: i["serve_evidence"]["packages"][0][
                "license_files"][0].__setitem__("sha256", "9" * 64)),
        ]
        for name, mutate in cases:
            with self.subTest(name=name):
                mutated = base_inputs()
                mutate(mutated)
                mutated["review_baseline"] = baseline
                gate = de.build_distribution_evidence(mutated)[
                    "publication_gate"
                ]
                self.assertFalse(gate["available"])
                self.assertTrue(any(
                    "package evidence drift" in item for item in gate["drift"]
                ))

    def test_component_map_and_docs_correct_scope(self):
        component_map = json.loads(
            (REPO / "packaging/xdna1/component-map.json").read_text()
        )
        notices = [
            item["repo"] for item in component_map["applicable_notices"]
        ]
        self.assertIn("LICENSE", notices)
        self.assertIn("THIRD_PARTY_NOTICES.md", notices)
        self.assertIn("source_provision_policy", component_map)
        self.assertTrue(component_map["distribution_review_gaps"])
        docs = (REPO / "docs/XDNA1.md").read_text()
        self.assertNotIn("components only)", docs)
        self.assertIn("/opt/fxdna/legal/LICENSE", docs)
        self.assertIn("Ubuntu 26.04", docs)
        dockerfile = (REPO / "packaging/xdna1/Dockerfile").read_text()
        self.assertIn("COPY LICENSE /opt/fxdna/legal/LICENSE", dockerfile)
        baseline = json.loads(
            (REPO / "packaging/xdna1/distribution-review.json").read_text()
        )
        self.assertEqual(baseline["schema_version"], 1)
        self.assertIn("inventory_fingerprints", baseline)
        self.assertIn("evidence_fingerprints", baseline)
        for key in (
            "ubuntu_packages", "python_serve", "python_compile",
            "project_bundled",
        ):
            self.assertIn(key, baseline["evidence_fingerprints"])


if __name__ == "__main__":
    unittest.main()
