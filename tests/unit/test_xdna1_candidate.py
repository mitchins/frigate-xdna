"""Hardware-free tests for the XDNA1 candidate guard/validation helpers."""

import sys
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "xdna1"))
import release_candidate as candidate  # noqa: E402

SHA = "a" * 40
DIGEST = "sha256:" + "b" * 64


class TestVersionAndRequest(unittest.TestCase):
    def test_accepts_non_rehearsal_rc(self):
        self.assertEqual(candidate.validate_version("0.1.0-rc.1"),
                         "0.1.0-rc.1")

    def test_rejects_rehearsal_stable_and_malformed_versions(self):
        for bad in ("0.0.0-rc.0", "0.1.0", "latest", "v0.1.0-rc.1",
                    "0.1.0-rc", "01.1.0-rc.1"):
            with self.subTest(bad=bad):
                with self.assertRaises(candidate.CandidateError):
                    candidate.validate_version(bad)

    def test_request_accepts_complete_inputs(self):
        result = candidate.validate_candidate_request(
            version="0.1.0-rc.1", source_sha=SHA,
            approval=candidate.APPROVAL_TOKEN, publish_requested="true",
            publish_enabled="true", git_ref="refs/heads/main",
            github_sha=SHA, head_sha=SHA, main_sha=SHA,
        )
        self.assertEqual(result["source_sha"], SHA)

    def test_request_rejects_unapproved_and_default_disabled(self):
        base = dict(
            version="0.1.0-rc.1", source_sha=SHA,
            approval=candidate.APPROVAL_TOKEN, publish_requested="true",
            publish_enabled="true", git_ref="refs/heads/main",
            github_sha=SHA, head_sha=SHA, main_sha=SHA,
        )
        cases = [
            {"approval": ""},
            {"publish_requested": "false"},
            {"publish_enabled": ""},
            {"git_ref": "refs/heads/feature"},
            {"github_sha": "c" * 40},
            {"head_sha": "c" * 40},
            {"main_sha": "c" * 40},
            {"version": "0.0.0-rc.0"},
            {"version": "0.1.0"},
        ]
        for change in cases:
            with self.subTest(change=change):
                kwargs = dict(base)
                kwargs.update(change)
                with self.assertRaises(candidate.CandidateError):
                    candidate.validate_candidate_request(**kwargs)


class TestGates(unittest.TestCase):
    def _getter(self, checks=None, gate="OK", revision=SHA,
                failing_check=None):
        checks = checks or [
            {"name": name, "status": "completed", "conclusion": "success"}
            for name in candidate.REQUIRED_CHECKS
        ]
        checks = list(checks) + [{
            "name": "Validate candidate inputs, CI and Sonar (read-only)",
            "status": "in_progress",
            "conclusion": None,
        }]
        if failing_check:
            checks = [
                {"name": failing_check, "status": "completed",
                 "conclusion": "failure"}
            ] + checks
        def getter(url, **kwargs):
            if "/check-runs" in url:
                return {"check_runs": checks}
            if "qualitygates" in url:
                return {"projectStatus": {"status": gate}}
            if "project_analyses" in url:
                return {"analyses": [{"revision": revision, "date": "now"}]}
            raise AssertionError(url)
        return getter

    def test_check_source_gates_accepts_green_ci_and_sonar(self):
        result = candidate.check_source_gates(
            SHA, "mitchins/frigate-xdna", "gh-token", "sonar-token",
            self._getter(),
        )
        self.assertEqual(result["sonar"]["gate"], "OK")
        self.assertEqual(len(result["checks"]), len(candidate.REQUIRED_CHECKS))

    def test_handoff_must_have_run_successfully(self):
        handoff = "XDNA1 candidate handoff rehearsal (loopback registry)"
        others = [
            dict(name=name, status="completed", conclusion="success")
            for name in candidate.REQUIRED_CHECKS if name != handoff
        ]
        skipped = dict(name=handoff, status="completed", conclusion="skipped")
        for checks in (others, [*others, skipped]):
            getter = self._getter(checks=checks)
            with self.assertRaisesRegex(candidate.CandidateError, "handoff rehearsal"):
                candidate._check_github_checks(
                    SHA, "mitchins/frigate-xdna", "fixture", getter
                )

    def test_check_source_gates_rejects_failed_missing_or_red_sonar(self):
        for getter in (
            self._getter(failing_check="GitGuardian Security Checks"),
            self._getter(gate="ERROR"),
            self._getter(revision="c" * 40),
        ):
            with self.subTest(getter=getter):
                with self.assertRaises(candidate.CandidateError):
                    candidate.check_source_gates(
                        SHA, "mitchins/frigate-xdna", "gh-token",
                        "sonar-token", getter,
                    )
        missing_token_getter = self._getter()
        with self.assertRaises(candidate.CandidateError):
            candidate.check_source_gates(
                SHA, "mitchins/frigate-xdna", "", "sonar-token",
                missing_token_getter,
            )

    def test_git_tag_unused_rejects_existing_exact_tag(self):
        def getter(url, **kwargs):
            if url.endswith("/v0.1.0-rc.1"):
                return [{"ref": "refs/tags/v0.1.0-rc.1"}]
            return []
        with self.assertRaises(candidate.CandidateError):
            candidate.check_git_tag_unused(
                "0.1.0-rc.1", "mitchins/frigate-xdna", "token", getter
            )

    def test_registry_tag_unused_checks_existing_and_unknown(self):
        def runner(created):
            return lambda args, **kwargs: created
        exists = CompletedProcess([], 0, "manifest", "")
        unknown = CompletedProcess(
            [], 1, "", "no such manifest: manifest unknown"
        )
        denied = CompletedProcess([], 1, "", "unauthorized")
        exists_runner = runner(exists)
        denied_runner = runner(denied)
        with self.assertRaises(candidate.CandidateError):
            candidate.check_registry_tag_unused(
                candidate.CANDIDATE_REGISTRY, "0.1.0-rc.1",
                docker_runner=exists_runner,
            )
        candidate.check_registry_tag_unused(
            candidate.CANDIDATE_REGISTRY, "0.1.0-rc.1",
            docker_runner=runner(unknown),
        )
        with self.assertRaises(candidate.CandidateError):
            candidate.check_registry_tag_unused(
                candidate.CANDIDATE_REGISTRY, "0.1.0-rc.1",
                docker_runner=denied_runner,
            )


class TestBuildEvidence(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.sbom = self.out / candidate.dry.SBOM_FILE
        self.sbom.write_bytes(b"{}")
        self.manifest = {"sbom_sha256": candidate.dry.sha256_file(self.sbom)}
        self.record = {
            "subject_name": candidate.CANDIDATE_REGISTRY,
            "subject_digest": DIGEST,
            "pull_reference": f"{candidate.CANDIDATE_REGISTRY}@{DIGEST}",
            "provenance_id": "101", "sbom_id": "102", **self.manifest,
        }
        self.path = self.out / "attestation-record.json"

    def check(self, digest=DIGEST):
        candidate._check_build_evidence(
            self.out, self.manifest, {"digest": DIGEST}, digest
        )

    def test_receipt_alone_cannot_qualify(self):
        with self.assertRaises(candidate.CandidateError):
            self.check()
        candidate.write_json(self.path, self.record)
        self.check()
        with self.assertRaises(candidate.CandidateError):
            self.check("")
        with self.assertRaises(candidate.CandidateError):
            self.check("sha256:" + "0" * 64)

    def test_attestation_record_must_match_the_candidate_and_sbom(self):
        for key in self.record:
            with self.subTest(key=key):
                candidate.write_json(self.path, {**self.record, key: ""})
                with self.assertRaises(candidate.CandidateError):
                    self.check()
        candidate.write_json(self.path, self.record)
        self.sbom.write_bytes(b'{"changed":true}')
        with self.assertRaises(candidate.CandidateError):
            self.check()


class TestRegistriesAndDigests(unittest.TestCase):
    def test_digest_and_registry_validation(self):
        self.assertEqual(candidate.validate_digest(DIGEST), DIGEST)
        for bad in ("sha256:abc", "md5:" + "a" * 32):
            with self.subTest(bad=bad):
                with self.assertRaises(candidate.CandidateError):
                    candidate.validate_digest(bad)
        local = "127.0.0.1:5000/mitchins/frigate-xdna-xdna1"
        self.assertEqual(candidate.validate_rehearsal_registry(local), local)
        with self.assertRaises(candidate.CandidateError):
            candidate.validate_rehearsal_registry(candidate.CANDIDATE_REGISTRY)
        with self.assertRaises(candidate.CandidateError):
            candidate.validate_publish_registry(local)
        self.assertEqual(
            candidate.validate_publish_registry(candidate.CANDIDATE_REGISTRY),
            candidate.CANDIDATE_REGISTRY,
        )

    def test_wrong_digest_rejected(self):
        with self.assertRaises(candidate.CandidateError):
            candidate._verify_digest_matches(
                "sha256:" + "0" * 64, DIGEST
            )
        self.assertIsNone(candidate._verify_digest_matches(DIGEST, DIGEST))


    def test_workflow_concurrency_is_global_and_fails_closed(self):
        text = (REPO / ".github/workflows/xdna1-candidate.yml").read_text()
        body = "\n".join(
            line for line in text.splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertIn("group: xdna1-candidate-publish", body)
        self.assertNotIn("group: xdna1-candidate-${{ inputs.version }}", body)
        self.assertIn("cancel-in-progress: false", body)


class TestRehearsalProbes(unittest.TestCase):
    def test_approval_probes_use_valid_candidate_version(self):
        labels = {
            candidate.dry.LABEL_SOURCE: candidate.dry.SOURCE_URL,
            candidate.dry.LABEL_REVISION: SHA,
            candidate.dry.LABEL_VERSION: "0.0.0-rc.0",
            candidate.dry.LABEL_CREATED: "2026-12-21T00:00:00Z",
            candidate.dry.LABEL_LICENSES: "MIT and Apache-2.0",
        }
        baked = {
            "schema_version": 1, "version": "0.0.0-rc.0", "revision": SHA,
        }
        manifest = {
            "version": "0.0.0-rc.0", "source_sha": SHA,
            "built_at": "2026-12-21T00:00:00Z",
            "image_digest": None, "published": False,
        }
        result = {
            "manifest": manifest,
            "sanity": {
                "identity": {
                    "labels": labels,
                    "baked": baked,
                    "fxdna_version_output": (
                        f"fxdna 0.0.0-rc.0 revision={SHA} "
                        "channel=release-candidate"
                    ),
                }
            },
            "rehearsal_receipt": {"rehearsal_registry_digest": DIGEST},
        }
        components = {
            name: True for name in candidate.dry.REQUIRED_COMPONENTS
        }
        with patch.object(
            candidate, "check_registry_tag_unused",
            side_effect=candidate.CandidateError("tag exists"),
        ):
            tests = candidate._rehearsal_negative_tests(
                "127.0.0.1:5000/mitchins/frigate-xdna-xdna1",
                "0.0.0-rc.0", result, {"components": components},
            )
        reasons = {item["name"]: item["reason"] for item in tests}
        self.assertIn("approval", reasons["unapproved_publication"])
        self.assertIn(
            "disabled by default", reasons["publish_disabled_default"]
        )


class TestWorkflowShape(unittest.TestCase):
    def test_candidate_workflow_is_manual_and_scoped(self):
        text = (REPO / ".github/workflows/xdna1-candidate.yml").read_text()
        body = "\n".join(
            line for line in text.splitlines()
            if not line.lstrip().startswith("#")
        )
        self.assertIn("workflow_dispatch:", body)
        self.assertNotIn("pull_request:", body)
        self.assertNotIn("\n  push:", body)
        self.assertIn("environment: xdna1-candidate", body)
        self.assertEqual(body.count("packages: write"), 1)
        self.assertIn(candidate.CANDIDATE_REGISTRY, body)
        self.assertIn("actions/attest-build-provenance@", body)
        self.assertIn("actions/attest@", body)
        self.assertIn("XDNA1_CANDIDATE_PUBLISH_ENABLED", body)
        build = (REPO / ".github/workflows/build.yml").read_text()
        self.assertIn("xdna1-candidate-rehearsal", build)
        self.assertIn("127.0.0.1:5000/mitchins/frigate-xdna-xdna1", build)


if __name__ == "__main__":
    unittest.main()
