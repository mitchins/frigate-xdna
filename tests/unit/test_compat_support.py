"""Unit tests: host-info / stability CLI surface, diagnose bundle
integration and the compatibility docs contract
(docs/COMPATIBILITY.md).
"""
import json
import os
import shutil
import tempfile
import unittest

from frigate_xdna import cli

from .test_stability_report import rec, write_run

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


def run_cli(argv, env_extra=None):
    import io
    from contextlib import redirect_stderr, redirect_stdout
    out, err = io.StringIO(), io.StringIO()
    old = dict(os.environ)
    data = tempfile.mkdtemp(prefix="fx-cli2-")
    try:
        os.environ["FXDNA_DATA_DIR"] = data
        if env_extra:
            os.environ.update(env_extra)
        with redirect_stdout(out), redirect_stderr(err):
            try:
                rc = cli.main(argv)
            except SystemExit as e:
                rc = e.code
        return rc, out.getvalue(), err.getvalue(), data
    finally:
        os.environ.clear()
        os.environ.update(old)
        shutil.rmtree(data, ignore_errors=True)


class HostInfoCLITest(unittest.TestCase):
    def test_json_is_valid_and_schema_stable(self):
        rc, out, err, _ = run_cli(["host-info", "--json"])
        self.assertEqual(rc, 0)
        doc = json.loads(out)
        self.assertEqual(doc["schema_version"], 1)
        for section in ("host", "npu", "power", "appliance"):
            self.assertIn(section, doc)
        emb = doc["appliance"]["embedded"]
        for key in ("xrt", "xdna_shim", "flexmlrt", "recipe"):
            self.assertIn(key, emb)
        # Appliance runtime is labelled, never confused with host XRT.
        self.assertIn("not host XRT", doc["note"])

    def test_text_output_renders(self):
        rc, out, err, _ = run_cli(["host-info"])
        self.assertEqual(rc, 0)
        self.assertIn("Appliance", out)
        self.assertIn("NPU", out)


class StabilityCLITest(unittest.TestCase):
    def test_report_with_no_runs_exits_not_ready(self):
        rc, out, err, _ = run_cli(["stability", "report", "--last"])
        self.assertEqual(rc, 3)
        self.assertIn("no stability run", err)

    def test_report_last_json(self):
        data = tempfile.mkdtemp(prefix="fx-stabcli-")
        try:
            write_run(data, "2026-09-29T09-00-00",
                      timeline=[rec(1, "H4", "PM_RESUME_REQUEST",
                                    "STARTED", cycle=3,
                                    submitted=4821, completed=4821)])
            import io
            from contextlib import redirect_stderr, redirect_stdout
            out, err = io.StringIO(), io.StringIO()
            old = dict(os.environ)
            os.environ["FXDNA_DATA_DIR"] = data
            try:
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(["stability", "report", "--last",
                                   "--json"])
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertEqual(rc, 0)
            doc = json.loads(out.getvalue())
            self.assertEqual(doc["interrupted"]["step"],
                             "PM_RESUME_REQUEST")
        finally:
            shutil.rmtree(data, ignore_errors=True)

    def test_run_requires_ref_or_configured(self):
        # run is implemented: dispatch reaches the runner, which
        # rejects a missing REF/--configured as invalid args.
        rc, out, err, _ = run_cli(["stability", "run"])
        self.assertEqual(rc, 2)
        self.assertIn("REF", err)

    def test_acknowledge_reason_required(self):
        rc, out, err, _ = run_cli(["stability", "acknowledge", "--last"])
        self.assertNotEqual(rc, 0)

    def test_acknowledge_without_interrupted_run(self):
        rc, out, err, _ = run_cli(
            ["stability", "acknowledge", "--last", "--reason", "x"])
        self.assertEqual(rc, 3)

    def test_report_json_pseudonymizes_plus_refs(self):
        data = tempfile.mkdtemp(prefix="fx-stabred-")
        try:
            write_run(data, "2026-09-29T07-00-00",
                      timeline=[rec(1, "H4", "PM_RESUME_REQUEST",
                                    "STARTED", cycle=1)],
                      metadata={
                          "schema_version": 1, "run_id": "r",
                          "model": {"family": "plus://TOPSECRETID",
                                    "resolution": 320}})
            import io
            from contextlib import redirect_stderr, redirect_stdout
            out, err = io.StringIO(), io.StringIO()
            old = dict(os.environ)
            os.environ["FXDNA_DATA_DIR"] = data
            try:
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(["stability", "report", "--last",
                                   "--json"])
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertEqual(rc, 0)
            blob = out.getvalue()
            self.assertNotIn("plus://TOPSECRETID", blob)
            self.assertIn("plus:", blob)
        finally:
            shutil.rmtree(data, ignore_errors=True)

    def test_report_rejects_path_shaped_run_id(self):
        rc, out, err, _ = run_cli(
            ["stability", "report", "../../etc", "--json"])
        self.assertEqual(rc, 3)


class DiagnoseIntegrationTest(unittest.TestCase):
    def test_bundle_contains_host_info_and_stability(self):
        data = tempfile.mkdtemp(prefix="fx-diag-")
        out_dir = tempfile.mkdtemp(prefix="fx-diag-out-")
        try:
            write_run(data, "2026-09-29T08-00-00",
                      timeline=[
                          rec(1, "H3", "PHASE", "COMPLETED"),
                          rec(2, "H4", "PM_RESUME_REQUEST", "STARTED",
                              cycle=1, submitted=10, completed=10)],
                      metadata={
                          "schema_version": 1, "run_id": "r",
                          "model": {"family": "plus://ABC123",
                                    "resolution": 320}})
            import io
            from contextlib import redirect_stderr, redirect_stdout
            out, err = io.StringIO(), io.StringIO()
            old = dict(os.environ)
            os.environ["FXDNA_DATA_DIR"] = data
            try:
                with redirect_stdout(out), redirect_stderr(err):
                    rc = cli.main(["diagnose", "--out", out_dir])
            finally:
                os.environ.clear()
                os.environ.update(old)
            self.assertEqual(rc, 0)
            names = set(os.listdir(out_dir))
            self.assertIn("host-info.json", names)
            self.assertIn("stability-summary.json", names)
            self.assertIn("stability-timeline.tail.jsonl", names)
            host = json.load(open(os.path.join(out_dir,
                                               "host-info.json")))
            self.assertEqual(host["schema_version"], 1)
            summary = json.load(open(
                os.path.join(out_dir, "stability-summary.json")))
            self.assertEqual(summary["interrupted"]["step"],
                             "PM_RESUME_REQUEST")
            # Plus ref in stability metadata is pseudonymized, not raw.
            blob = json.dumps(summary)
            self.assertNotIn("plus://ABC123", blob)
            self.assertIn("plus:", blob)
        finally:
            shutil.rmtree(data, ignore_errors=True)
            shutil.rmtree(out_dir, ignore_errors=True)

    def test_bundle_without_stability_still_has_host_info(self):
        out_root = tempfile.mkdtemp(prefix="fx-diag2-")
        try:
            rc, out, err, _ = run_cli(
                ["diagnose", "--out", os.path.join(out_root, "d")])
            names = set(os.listdir(os.path.join(out_root, "d")))
            self.assertIn("host-info.json", names)
            self.assertNotIn("stability-summary.json", names)
            manifest = json.load(open(os.path.join(out_root, "d",
                                                   "manifest.json")))
            self.assertIn("host-info.json", manifest["files"])
        finally:
            shutil.rmtree(out_root, ignore_errors=True)


class CompatibilityDocTest(unittest.TestCase):
    def setUp(self):
        self.doc = open(os.path.join(REPO, "docs", "COMPATIBILITY.md"),
                        encoding="utf-8").read()

    def _summary_rows(self):
        rows = []
        in_table = False
        for line in self.doc.splitlines():
            if line.startswith("| ID |"):
                in_table = True
                continue
            if in_table:
                if not line.startswith("|"):
                    break
                cells = [c.strip() for c in line.strip("|").split("|")]
                if set(cells[0]) <= {"-", ":"} or not cells[0]:
                    continue
                rows.append(cells)
        return rows

    def test_summary_columns_self_contained(self):
        rows = self._summary_rows()
        self.assertEqual(len(rows), 5)
        for cells in rows:
            # ID, Hardware/NPU, BIOS/PI, Kernel, amdxdna, NPU FW,
            # Appliance runtime, Workload, Result.
            self.assertEqual(len(cells), 9, cells)
            for cell in cells:
                self.assertTrue(cell, f"empty cell in {cells[0]}")

    def test_seeded_rows_and_result_classes(self):
        rows = self._summary_rows()
        ids = [r[0] for r in rows]
        self.assertEqual(
            ids, ["[O-001](#o-001)", "[O-002](#o-002)",
                  "[O-003](#o-003)", "[O-004](#o-004)",
                  "[O-005](#o-005)"])
        allowed = ("PASS", "LIMITED", "FAIL", "RESET", "UNKNOWN")
        for r in rows:
            verdict = r[-1].strip("* ")
            head = verdict.split("—")[0].strip()
            self.assertIn(head, allowed, r)

    def test_no_relative_or_banned_vocabulary(self):
        # Self-containment rule: no technical value expressed
        # relative to another observation — checked over the whole
        # doc. Support/certification vocabulary is banned only in
        # rows and detail records: the intro may *disclaim* those
        # words when explaining what PASS does not mean.
        for phrase in ("same as", "same amdxdna", "same srcversion",
                       "same in-tree", "same host", "same driver",
                       "as above", "unless otherwise stated",
                       "unchanged"):
            self.assertNotIn(phrase, self.doc.lower(),
                             f"banned phrase {phrase!r} in doc")
        body = self.doc[self.doc.index("## Summary table"):]
        for phrase in ("certified", "unsupported", "supported "):
            self.assertNotIn(phrase, body.lower(),
                             f"support claim {phrase!r} in records")
        for r in self._summary_rows():
            joined = " ".join(r).lower()
            self.assertNotRegex(joined, r"\bsame\b", joined)

    def test_runtime_ids_immutable_section(self):
        self.assertIn("## Runtime IDs", self.doc)
        self.assertIn("### R-001", self.doc)
        for literal in ("XRT:        2.25.37",
                        "XDNA shim:  2.25.260102.56",
                        "FlexMLRT:   1.8.0",
                        "recipe:     bf16-vaiml-v1"):
            self.assertIn(literal, self.doc)

    def test_o003_represents_both_reset_observations(self):
        detail = self._detail("O-003")
        self.assertIn("Radeon/LLM", detail)
        self.assertIn("no intentional concurrent GPU workload",
                      detail)
        self.assertIn("0x08000800", detail)
        # The code is observed; its meaning is not. The record must
        # not present a mechanism as the host's reported reason.
        self.assertIn("reset-reason code 0x08000800", detail)
        self.assertNotIn('"uncorrected error caused a data fabric sync',
                         detail)
        self.assertNotIn("data fabric sync flood**", self.doc)
        self.assertIn("StrixHaloPI-FP11 1.0.0.2", detail)
        self.assertIn("Ubuntu 26.04.1", detail)
        self.assertIn("7.0.0-34-generic", detail)
        self.assertIn("2.21.75", detail)

    def test_o004_literal_values_and_intentional_kill(self):
        detail = self._detail("O-004")
        for literal in ("03.05", "1.0.0.2", "7.0.14-14-pve",
                        "4612EC552523E4C8FB4B5E5", "1.1.2.65",
                        "c7009a1cf132aa2659214b9143f9d5d580da3"
                        "e95e82b9b39baaa94d7d485c3d4",
                        "ebb8220f4a568778391025a2a4a858a306915cd3"
                        "6c032da887efab3f2d3858ae",
                        "13.7 ms", "14.3 ms", "910/910",
                        "SIGKILL", "intentional"):
            self.assertIn(literal, detail)
        # identities are never truncated with an ellipsis in a record
        self.assertNotRegex(detail, r"[0-9a-f]{8}…")
        self.assertNotRegex(self._detail("O-005"), r"[0-9a-f]{8}…")

    def test_every_detail_record_is_self_contained(self):
        for oid in ("O-001", "O-002", "O-003", "O-004", "O-005"):
            detail = self._detail(oid)
            # The driver srcversion is literal in every record.
            self.assertIn("4612EC552523E4C8FB4B5E5", detail, oid)
            self.assertIn("Appliance runtime:  R-001", detail, oid)
            self.assertNotRegex(detail.lower(), r"\bsame\b", oid)

    def _detail(self, oid: str) -> str:
        """One detail record: from its heading to the next record or
        the next top-level section, whichever comes first."""
        start = self.doc.index(f"### {oid}")
        ends = [i for i in (self.doc.find("### ", start + 4),
                            self.doc.find("\n## ", start + 4)) if i != -1]
        return self.doc[start:min(ends) if ends else len(self.doc)]

    def test_o005_is_literal_and_carries_its_limitation(self):
        detail = self._detail("O-005")
        for literal in ("03.06 (INSYDE Corp., 2026-07-13)", "1.0.0.2",
                        "7.0.14-14-pve", "4612EC552523E4C8FB4B5E5",
                        "1.1.2.65", "1022:17f0", "0x11", "f111:000a",
                        "2f5707627127dc8eb3fc4b3da8c9e443a3e828a6",
                        "c7009a1cf132aa2659214b9143f9d5d580da3"
                        "e95e82b9b39baaa94d7d485c3d4",
                        "ebb8220f4a568778391025a2a4a858a306915cd3"
                        "6c032da887efab3f2d3858ae",
                        "918 submitted / 918", "13.54 ms"):
            self.assertIn(literal, detail)
        # honest scope: one run, not a soak; unseen contexts unknown
        self.assertIn("not a soak", detail)
        self.assertIn("PID namespace", detail)
        self.assertTrue(self._detail("O-005").rstrip().endswith("```"))
        # its own BIOS line is 03.06, not borrowed from another
        # record; a pointer to another record by ID is allowed, a
        # relative value is not (and the generic scan above enforces
        # that for every record)
        self.assertRegex(detail, r"BIOS:\s+03\.06 \(INSYDE Corp\., 2026-07-13\)")
        self.assertNotRegex(detail, r"\bsame\b")

    def test_external_section_is_present_and_labelled(self):
        self.assertIn(
            "Related platform observations — not frigate-xdna "
            "compatibility results", self.doc)

    def test_design_rules_state_self_containment(self):
        self.assertIn(
            "Each observation is self-contained", self.doc)
        self.assertIn("never a redefinition", self.doc)

    def test_host_evidence_script_exists_and_is_syntax_clean(self):
        script = os.path.join(REPO, "tools",
                              "collect-host-evidence.sh")
        self.assertTrue(os.access(script, os.X_OK))
        import subprocess
        rc = subprocess.call(["bash", "-n", script],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
        self.assertEqual(rc, 0)

    def test_issue_template_exists(self):
        path = os.path.join(REPO, ".github", "ISSUE_TEMPLATE",
                            "compatibility-report.yml")
        self.assertTrue(os.path.isfile(path))
        with open(path, encoding="utf-8") as f:
            first = f.readline()
        # GitHub issue forms are YAML; a bare .md template cannot
        # render dropdowns/required fields.
        self.assertEqual(first, "name: Compatibility observation\n")

    def test_interfaces_documents_new_commands(self):
        iface = open(os.path.join(REPO, "docs", "INTERFACES.md"),
                     encoding="utf-8").read()
        for cmd in ("host-info", "stability report",
                    "stability acknowledge", "stability run"):
            self.assertIn(cmd, iface)


if __name__ == "__main__":
    unittest.main()
