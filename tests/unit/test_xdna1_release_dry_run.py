"""Hardware-free tests for the XDNA1 release dry-run helpers (OPEN-07)."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "xdna1"))
SCRIPT = REPO / "tools" / "xdna1" / "release_dry_run.py"
SPEC = importlib.util.spec_from_file_location("xdna1_release_dry_run", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot load {SCRIPT}")
dry = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dry)


class TestDockerfilePins(unittest.TestCase):
    def test_repo_dockerfile_is_digest_pinned(self):
        info = dry.check_dockerfile_pins(dry.DOCKERFILE)
        self.assertEqual(info["base_digest"], dry.BASE_DIGEST)
        self.assertEqual(info["stages"], ["build", ""])

    def test_rejects_floating_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Dockerfile"
            text = dry.DOCKERFILE.read_text(encoding="utf-8")
            path.write_text(
                text.replace(dry.EXPECTED_FROM, "ubuntu:26.04"),
                encoding="utf-8",
            )
            with self.assertRaises(dry.DryRunError):
                dry.check_dockerfile_pins(path)


class TestRequirements(unittest.TestCase):
    def test_repo_requirements_are_hash_pinned(self):
        for rel in (
            dry.REQUIREMENTS_BUILD,
            dry.REQUIREMENTS_SERVE,
            dry.REQUIREMENTS_COMPILE,
        ):
            pins = dry.parse_requirement_file(REPO / rel)
            self.assertTrue(pins)
            self.assertIn("numpy", pins)

    def test_rejects_unhashed_requirement(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "requirements.txt"
            path.write_text("numpy==2.5.5\n", encoding="utf-8")
            with self.assertRaises(dry.DryRunError):
                dry.parse_requirement_file(path)

    def test_reconcile_missing_mismatch_and_extras(self):
        pins = {"numpy": "2.5.5", "onnx": "1.23.0"}
        inv = {
            "packages": [
                {"name": "NumPy", "version": "2.5.5"},
                {"name": "onnx", "version": "1.22.0"},
                {"name": "pip", "version": "26.2.1"},
            ]
        }
        result = dry.reconcile_one(pins, inv)
        self.assertFalse(result["ok"])
        self.assertEqual(result["mismatched"][0]["package"], "onnx")
        self.assertEqual(
            [item["name"] for item in result["extras"]], ["pip"]
        )
        inv["packages"][1]["version"] = "1.23.0"
        self.assertTrue(dry.reconcile_one(pins, inv)["ok"])
        del inv["packages"][0]
        self.assertIn("numpy", dry.reconcile_one(pins, inv)["missing"])


class TestSbom(unittest.TestCase):
    def _sbom(self):
        meta = {"checkout_kind": "pull_request_test_merge"}
        apt = [
            {"name": "libc6", "version": "2.41-1", "arch": "amd64"},
            {"name": "python3", "version": "3.14.0-1", "arch": "amd64"},
        ]
        serve = {
            "python": "3.14.0",
            "prefix": "/opt/fxdna/venv",
            "packages": [
                {"name": "numpy", "version": "2.5.5"},
                {"name": "pip", "version": "26.2.1"},
            ],
        }
        compile_inv = {
            "python": "3.14.0",
            "prefix": "/opt/fxdna/compile-venv",
            "packages": [{"name": "numpy", "version": "2.5.5"}],
        }
        return dry.build_sbom(
            meta, "0.0.0-rc.0", "sha256:" + "a" * 64, "b" * 40,
            apt, serve, compile_inv, {"numpy": "2.5.5"},
            {"numpy": "2.5.5"}, "c" * 64,
        )

    def test_sbom_is_cyclonedx_1_5_and_validates(self):
        doc = self._sbom()
        self.assertEqual(doc["bomFormat"], "CycloneDX")
        self.assertEqual(doc["specVersion"], "1.5")
        refs = [comp["bom-ref"] for comp in doc["components"]]
        self.assertEqual(len(refs), len(set(refs)))
        self.assertEqual(len(refs), 5)
        self.assertTrue(any(ref.startswith("deb:") for ref in refs))
        self.assertTrue(any(ref.startswith("pypi:serve:") for ref in refs))
        self.assertTrue(any(ref.startswith("pypi:compile:") for ref in refs))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sbom.json"
            dry.write_json(path, doc)
            result = dry.validate_sbom(path)
        self.assertTrue(result["ok"])
        self.assertIn("ACCEPT", result["stdout"])
        self.assertEqual(doc["serialNumber"], self._sbom()["serialNumber"])

    def test_sbom_marks_unpinned_packages(self):
        doc = self._sbom()
        props = {}
        for comp in doc["components"]:
            if comp["bom-ref"].startswith("pypi:serve:"):
                props[comp["name"]] = {
                    item["name"]: item["value"]
                    for item in comp["properties"]
                }
        self.assertEqual(props["numpy"]["fxdna:pin-status"], "pinned")
        self.assertEqual(props["pip"]["fxdna:pin-status"], "unpinned")


class TestIdentityAndComponents(unittest.TestCase):
    def _manifest(self):
        return {
            "version": "0.0.0-rc.0",
            "source_sha": "b" * 40,
            "built_at": "2026-12-21T00:00:00Z",
            "image_digest": None,
            "published": False,
        }

    def _labels(self):
        return {
            dry.LABEL_SOURCE: dry.SOURCE_URL,
            dry.LABEL_REVISION: "b" * 40,
            dry.LABEL_VERSION: "0.0.0-rc.0",
            dry.LABEL_CREATED: "2026-12-21T00:00:00Z",
            dry.LABEL_LICENSES: "MIT and Apache-2.0 WITH LLVM-exception",
        }

    def _baked(self):
        return {
            "schema_version": 1,
            "version": "0.0.0-rc.0",
            "revision": "b" * 40,
        }

    def test_identity_accepts_matching_inputs(self):
        self.assertTrue(dry.validate_identity(
            "0.0.0-rc.0", "b" * 40, "2026-12-21T00:00:00Z",
            self._labels(), self._baked(),
            f"fxdna 0.0.0-rc.0 revision={'b' * 40} channel=release-candidate",
            self._manifest(),
        ))

    def test_identity_rejects_mismatched_label_or_baked_revision(self):
        valid_labels = self._labels()
        valid_baked = self._baked()
        manifest = self._manifest()
        version_line = (
            f"fxdna 0.0.0-rc.0 revision={'b' * 40} "
            "channel=release-candidate"
        )
        bad_labels = dict(valid_labels)
        bad_labels[dry.LABEL_REVISION] = "c" * 40
        with self.assertRaises(dry.DryRunError):
            dry.validate_identity(
                "0.0.0-rc.0", "b" * 40, "2026-12-21T00:00:00Z",
                bad_labels, valid_baked, version_line, manifest,
            )
        bad_baked = dict(valid_baked)
        bad_baked["revision"] = "c" * 40
        with self.assertRaises(dry.DryRunError):
            dry.validate_identity(
                "0.0.0-rc.0", "b" * 40, "2026-12-21T00:00:00Z",
                valid_labels, bad_baked, version_line, manifest,
            )

    def test_required_components_and_negative_tests(self):
        components = {name: True for name in dry.REQUIRED_COMPONENTS}
        self.assertTrue(dry.validate_required_components(components))
        components["legal_notices"] = False
        with self.assertRaises(dry.DryRunError):
            dry.validate_required_components(components)
        all_true = {name: True for name in dry.REQUIRED_COMPONENTS}
        results = dry.run_negative_tests(
            "0.0.0-rc.0", "b" * 40, "2026-12-21T00:00:00Z",
            self._labels(), self._baked(),
            f"fxdna 0.0.0-rc.0 revision={'b' * 40} channel=release-candidate",
            self._manifest(), all_true,
        )
        self.assertTrue(all(item["ok"] for item in results))
        self.assertEqual(
            [item["name"] for item in results],
            ["identity_label_mismatch", "identity_baked_mismatch",
             "missing_required_component"],
        )

    def test_records_only_rejects_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "manifest.json").write_text("{}", encoding="utf-8")
            dry.ensure_records_only(path)
            (path / "model.rai").write_bytes(b"x")
            with self.assertRaises(dry.DryRunError):
                dry.ensure_records_only(path)


class TestCompileContainer(unittest.TestCase):
    def setUp(self):
        self.cid = "d" * 64
        self.mock_run = self.enterContext(patch.object(dry.subprocess, "run"))
        self.started = CompletedProcess([], 0, self.cid + "\n", "")
        self.removed = CompletedProcess([], 0, self.cid, "")
        self.failed = CompletedProcess([], 1, "", "remove failed")
        self.remove_cmd = ["docker", "rm", "-f", self.cid]

    def _exercise(self, *, fail_compile=False):
        with dry._compile_container("image") as container:
            self.assertEqual(container, self.cid)
            if fail_compile:
                raise dry.DryRunError("compile failed")

    def test_removal_failure_rejects_successful_work(self):
        self.mock_run.side_effect = [self.started, self.failed]
        with self.assertRaisesRegex(dry.DryRunError, "remove failed"):
            self._exercise()
        self.assertEqual(self.mock_run.call_args.args[0], self.remove_cmd)

    def test_compile_failure_still_removes_owned_container(self):
        self.mock_run.side_effect = [self.started, self.removed]
        with self.assertRaisesRegex(dry.DryRunError, "compile failed"):
            self._exercise(fail_compile=True)
        self.assertEqual(self.mock_run.call_args.args[0], self.remove_cmd)

    def test_double_failure_reports_both_errors(self):
        self.mock_run.side_effect = [self.started, self.failed]
        errors = "(?s)compile failed.*remove failed"
        with self.assertRaisesRegex(dry.DryRunError, errors):
            self._exercise(fail_compile=True)


class TestComponentMap(unittest.TestCase):
    def test_component_map_records_notices_and_gaps(self):
        doc = json.loads(
            (REPO / "packaging/xdna1/component-map.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(doc["schema_version"], 1)
        self.assertTrue(doc["components"])
        self.assertTrue(doc["distribution_review_gaps"])
        notices = [item["repo"] for item in doc["applicable_notices"]]
        self.assertIn("LICENSE", notices)
        self.assertIn("THIRD_PARTY_NOTICES.md", notices)
        self.assertIn(
            "licenses/Apache-2.0-with-LLVM-exception.txt", notices
        )
        for rel in notices:
            self.assertTrue((REPO / rel).is_file())
        self.assertNotIn("amd-eula", json.dumps(doc).lower())


if __name__ == "__main__":
    unittest.main()
