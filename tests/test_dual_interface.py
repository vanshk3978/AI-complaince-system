"""Regression and integration tests for Beginner Mode & Advanced Mode dual interface."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from streamlit.testing.v1 import AppTest

import ai_studio_code
import audit_db
import compliance_core


class TestDualInterfaceExperience(unittest.TestCase):
    """Comprehensive verification across Beginner Mode, Advanced Mode, persistence, exports, and edge states."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp(prefix="dual_ui_test_")
        self.orig_db_path = audit_db.DEFAULT_DB_PATH
        self.db_path = os.path.join(self.temp_dir, "test_dual.db")
        audit_db.DEFAULT_DB_PATH = self.db_path

        # Backup real .env if present so AppTest mode writes never leave side effects
        self.env_path = ai_studio_code.ENV_FILE_PATH
        self._had_env = os.path.exists(self.env_path)
        self._orig_env_bytes = None
        if self._had_env:
            with open(self.env_path, "rb") as f:
                self._orig_env_bytes = f.read()
        self._orig_env_var = os.environ.pop(ai_studio_code.UI_INTERFACE_MODE_ENV_KEY, None)

        # Ensure clean first-launch .env without UI_INTERFACE_MODE
        if self._had_env:
            lines = [
                ln for ln in self._orig_env_bytes.decode("utf-8").splitlines(True)
                if not ln.strip().startswith(f"{ai_studio_code.UI_INTERFACE_MODE_ENV_KEY}=")
            ]
            with open(self.env_path, "w", encoding="utf-8") as f:
                f.writelines(lines)

    def tearDown(self):
        audit_db.DEFAULT_DB_PATH = self.orig_db_path
        if self._had_env and self._orig_env_bytes is not None:
            with open(self.env_path, "wb") as f:
                f.write(self._orig_env_bytes)
        elif not self._had_env and os.path.exists(self.env_path):
            os.remove(self.env_path)

        if self._orig_env_var is not None:
            os.environ[ai_studio_code.UI_INTERFACE_MODE_ENV_KEY] = self._orig_env_var
        else:
            os.environ.pop(ai_studio_code.UI_INTERFACE_MODE_ENV_KEY, None)

        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _seed_diverse_records(self):
        """Seed Compliant, High-Risk Non-Compliant, Insufficient Evidence, and Parse-Error records."""
        audit_db.init_audit_db(self.db_path)
        id_ok = audit_db.save_audit_record(
            regulation_title="EU AI Transparency Act 2025",
            regulation_text="Organizations must test models for bias quarterly.",
            status="COMPLIANT",
            reason="Internal AI policy mandates quarterly bias testing and decision logging.",
            findings=[
                {
                    "source_document": "POL-002-ai-systems.txt",
                    "exact_quotation": "quarterly fairness testing",
                    "regulatory_provision": "Article 14",
                    "discrepancy": "Satisfied",
                    "recommended_action": "Continue schedule.",
                    "is_verified": True,
                    "verification_level": "VERIFIED",
                }
            ],
            recommended_action="Maintain periodic audits.",
            db_path=self.db_path,
        )
        id_high_risk = audit_db.save_audit_record(
            regulation_title="Digital Privacy Act of 2026 - Erasure",
            regulation_text="Delete user personal data permanently within 30 days.",
            status="NON_COMPLIANT",
            reason="Critical conflict: policy permits 12-month archive retention with unencrypted backup.",
            findings=[
                {
                    "source_document": "POL-001-data-retention.txt",
                    "exact_quotation": "soft-deleted and archived for 12 months",
                    "regulatory_provision": "Section 4.1",
                    "discrepancy": "12-month archive violates 30-day permanent erasure mandate.",
                    "recommended_action": "Enforce hard delete within 30 days.",
                    "is_verified": True,
                    "verification_level": "VERIFIED",
                },
                {
                    "source_document": "POL-001-data-retention.txt",
                    "exact_quotation": "opt out by contacting support",
                    "regulatory_provision": "Section 4.2",
                    "discrepancy": "Opt-out model violates explicit opt-in requirement.",
                    "recommended_action": "Switch to opt-in consent.",
                    "is_verified": True,
                    "verification_level": "VERIFIED",
                },
            ],
            recommended_action="Rewrite retention and consent clauses immediately.",
            db_path=self.db_path,
        )
        id_insuff = audit_db.save_audit_record(
            regulation_title="Maritime Transport Security Code",
            regulation_text="All shipping vessels must inspect cargo manifest daily.",
            status="INSUFFICIENT_EVIDENCE",
            reason="Indexed corporate policies contain no maritime shipping controls.",
            findings=[],
            recommended_action="Upload maritime compliance policy if applicable.",
            db_path=self.db_path,
        )
        return id_ok, id_high_risk, id_insuff

    def test_1_mode_preference_default_and_restart_persistence(self):
        """Verify first launch opens in Beginner Mode and persists changes in lightweight .env config."""
        tmp_env = os.path.join(self.temp_dir, "prefs.env")
        self.assertEqual(ai_studio_code.load_ui_mode_preference(tmp_env), "beginner")

        self.assertTrue(ai_studio_code.save_ui_mode_preference("advanced", tmp_env))
        self.assertEqual(ai_studio_code.load_ui_mode_preference(tmp_env), "advanced")

        self.assertTrue(ai_studio_code.save_ui_mode_preference("beginner", tmp_env))
        self.assertEqual(ai_studio_code.load_ui_mode_preference(tmp_env), "beginner")

        # Invalid mode must be rejected cleanly without corrupting preference
        self.assertFalse(ai_studio_code.save_ui_mode_preference("unknown_mode", tmp_env))
        self.assertEqual(ai_studio_code.load_ui_mode_preference(tmp_env), "beginner")

    def test_2_first_launch_beginner_mode_and_bidirectional_switching(self):
        """Verify first launch opens Beginner Mode, switches cleanly to Advanced & back, and updates layout/labels."""
        self._seed_diverse_records()

        at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
        at.run()
        self.assertFalse(at.exception)

        # First launch opens in Beginner Mode
        self.assertEqual(at.session_state["interface_mode"], "beginner")
        md_all = "\n".join(m.value for m in at.markdown)
        self.assertIn("Compliance Check Home", md_all)
        self.assertIn("Your Compliance Health", md_all)
        self.assertIn("Recent Checks", md_all)
        self.assertIn("QUICK STATUS", md_all)
        self.assertNotIn("SYSTEM CONNECTIONS", md_all)

        # Switch to Advanced Mode using sidebar mode radio
        mode_radio = at.sidebar.radio[0]
        self.assertEqual(list(mode_radio.options), ["Beginner", "Advanced"])
        mode_radio.set_value("advanced").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["interface_mode"], "advanced")

        md_adv = "\n".join(m.value for m in at.markdown)
        self.assertIn("Governance &amp; Policy Monitoring Platform", md_adv)
        self.assertIn("Evidence Integrity", md_adv)
        self.assertIn("SYSTEM CONNECTIONS", md_adv)
        self.assertNotIn("QUICK STATUS", md_adv)
        self.assertNotIn("`None`", md_adv)

        # Survives rerun in Advanced Mode
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["interface_mode"], "advanced")

        # Simulated app restart (new AppTest instance) reads persisted Advanced preference
        at_restarted = AppTest.from_file("ai_studio_code.py", default_timeout=45)
        at_restarted.run()
        self.assertFalse(at_restarted.exception)
        self.assertEqual(at_restarted.session_state["interface_mode"], "advanced")

        # Switch back to Beginner Mode
        at_restarted.sidebar.radio[0].set_value("beginner").run()
        self.assertFalse(at_restarted.exception)
        self.assertEqual(at_restarted.session_state["interface_mode"], "beginner")
        md_back = "\n".join(m.value for m in at_restarted.markdown)
        self.assertIn("Compliance Check Home", md_back)

    def test_3_all_seven_workspaces_both_modes_with_diverse_data(self):
        """Verify all 7 workspaces work cleanly in both Beginner & Advanced modes with diverse DB data."""
        self._seed_diverse_records()
        at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
        at.run()
        self.assertFalse(at.exception)

        # Navigate all 7 workspaces in Beginner Mode (checking mode stays beginner)
        expected_ws_markers = {
            "overview": "Compliance Check Home",
            "audit": "Check a Document Against Your Policies",
            "policies": "My Organization",
            "analytics": "Compliance Results &amp; Insights",
            "drift": "Track Important Rule &amp; Policy Updates",
            "reports": "Reports &amp; Certificates",
            "health": "Is Everything Ready?",
        }
        for ws in ai_studio_code.WORKSPACE_KEYS:
            at.sidebar.radio[1].set_value(ws).run()
            self.assertFalse(at.exception, f"Beginner workspace {ws} failed: {at.exception}")
            self.assertEqual(at.session_state["interface_mode"], "beginner")
            self.assertEqual(at.session_state["active_workspace"], ws)
            md = "\n".join(m.value for m in at.markdown)
            self.assertIn(expected_ws_markers[ws], md)

        # Switch to Advanced Mode while staying on the active workspace ('health')
        at.sidebar.radio[0].set_value("advanced").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_workspace"], "health")
        self.assertIn("Local AI &amp; Storage Infrastructure Diagnostics", "\n".join(m.value for m in at.markdown))

        # Navigate all 7 workspaces in Advanced Mode
        adv_markers = {
            "overview": "Governance &amp; Policy Monitoring Platform",
            "audit": "Three-Stage Regulatory Compliance Evaluation",
            "policies": "Internal Policy Corpus &amp; Vector Indexing",
            "analytics": "Audit History, Risk Matrix &amp; Evidence Analytics",
            "drift": "Regulatory Change &amp; Policy Drift Console",
            "reports": "Compliance Certificates &amp; Governance Exports",
            "health": "Local AI &amp; Storage Infrastructure Diagnostics",
        }
        for ws in ai_studio_code.WORKSPACE_KEYS:
            at.sidebar.radio[1].set_value(ws).run()
            self.assertFalse(at.exception, f"Advanced workspace {ws} failed: {at.exception}")
            self.assertEqual(at.session_state["interface_mode"], "advanced")
            md = "\n".join(m.value for m in at.markdown)
            self.assertIn(adv_markers[ws], md)

    def test_4_empty_db_and_empty_policies_state_safety(self):
        """Verify meaningful empty states in both Beginner & Advanced modes when DB & policies are empty."""
        # Create isolated empty DB (without seeding sample rows)
        audit_db.init_audit_db(self.db_path)
        self.assertEqual(len(audit_db.get_audit_records(db_path=self.db_path)), 0)

        empty_pol_dir = os.path.join(self.temp_dir, "empty_policies")
        os.makedirs(empty_pol_dir, exist_ok=True)

        # Verify Home, Analytics, Reports & Policies with 0 records and 0 policy files
        with patch.object(ai_studio_code, "seed_mock_history_if_empty", create=True), \
             patch("audit_db.seed_mock_history_if_empty"):
            at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
            at.run()
            self.assertFalse(at.exception)
            for ws in ("overview", "analytics", "reports"):
                at.sidebar.radio[1].set_value(ws).run()
                self.assertFalse(at.exception, f"Beginner empty DB {ws} raised: {at.exception}")

            at.sidebar.radio[0].set_value("advanced").run()
            for ws in ("overview", "analytics", "reports"):
                at.sidebar.radio[1].set_value(ws).run()
                self.assertFalse(at.exception, f"Advanced empty DB {ws} raised: {at.exception}")

        # Verify empty policies rendering path directly via isolated POLICIES_DIR
        orig_pol_dir = compliance_core.DEFAULT_POLICIES_DIR
        try:
            compliance_core.DEFAULT_POLICIES_DIR = empty_pol_dir
            with patch("ai_studio_code.POLICIES_DIR", empty_pol_dir):
                # Health view handles 0 policies cleanly
                status_msgs = []
                with patch("streamlit.columns", side_effect=lambda spec, **kw: [unittest.mock.MagicMock() for _ in range(spec if isinstance(spec, int) else len(spec))]), \
                     patch("streamlit.container", return_value=unittest.mock.MagicMock()), \
                     patch("streamlit.info") as m_info, \
                     patch("streamlit.expander", return_value=unittest.mock.MagicMock()), \
                     patch("streamlit.markdown"), \
                     patch("streamlit.caption"), \
                     patch("streamlit.button", return_value=False), \
                     patch("streamlit.file_uploader", return_value=None):
                    ai_studio_code.render_beginner_policies(
                        selected_embed="BAAI/bge-small-en-v1.5",
                        selected_llm="qwen3:1.7b",
                        ollama_url="http://localhost:11434",
                        ollama_reachable=True,
                        embed_err=None,
                        indexed_points=0,
                        vector_dim=384,
                        index_meta=None,
                    )
                    m_info.assert_any_call("No policy documents found yet. Upload your first policy above.")
        finally:
            compliance_core.DEFAULT_POLICIES_DIR = orig_pol_dir

    def test_5_mode_switch_preserves_uploaded_files_and_audit_results_without_retriggering(self):
        """Switching Beginner <-> Advanced keeps staged files & last_audit_view and triggers 0 extra audits."""
        self._seed_diverse_records()
        at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
        at.run()
        at.sidebar.radio[1].set_value("audit").run()

        # Pre-populate staged uploaded document + completed audit result cleanly in session state
        mock_pdf_bytes = b"%PDF-1.4\n1 0 obj <<>> endobj\ntrailer <<>>\n%%EOF"
        staged_doc = ai_studio_code._StagedUploadedFile(mock_pdf_bytes, "eu_directive_upload.pdf")

        mock_audit_res = {
            "audit_id": 1,
            "regulation_title": "Uploaded Directive Check",
            "regulation_text": "All personal data must be purged in 30 days.",
            "status": "NON_COMPLIANT",
            "structured_res": {
                "status": "NON_COMPLIANT",
                "reason": "12-month archive exceeds 30-day rule.",
                "findings": [
                    {
                        "source_document": "POL-001-data-retention.txt",
                        "exact_quotation": "archived for 12 months",
                        "regulatory_provision": "Section 4.1",
                        "discrepancy": "12 months > 30 days",
                        "recommended_action": "Purge in 30 days.",
                        "is_verified": True,
                        "verification_level": "VERIFIED",
                    }
                ],
                "recommended_action": "Fix archive timeline.",
                "limitations": "Requires counsel review.",
            },
            "verified_findings": [
                {
                    "source_document": "POL-001-data-retention.txt",
                    "exact_quotation": "archived for 12 months",
                    "regulatory_provision": "Section 4.1",
                    "discrepancy": "12 months > 30 days",
                    "recommended_action": "Purge in 30 days.",
                    "is_verified": True,
                    "verification_level": "VERIFIED",
                    "verification_note": "Verified verbatim in POL-001-data-retention.txt",
                }
            ],
            "evidence_summary": {"total_findings": 1, "verified_count": 1, "partial_count": 0, "unverified_count": 0, "evidence_confidence_pct": 100.0},
            "retrieved_nodes": [],
            "retrieval_stats": {"unique_documents_scanned": ["POL-001-data-retention.txt"], "corpus_coverage_pct": 100.0},
            "timings": {"retrieval_s": 0.1, "llm_s": 1.0, "verify_s": 0.01, "total_s": 1.11},
        }

        with patch.object(compliance_core.ComplianceAuditEngine, "run_single_audit") as spy_single, \
             patch.object(compliance_core.ComplianceAuditEngine, "run_batch_audit") as spy_batch:
            at.session_state["staged_input_mode"] = "files"
            at.session_state["staged_reg_files"] = [{"name": staged_doc.name, "size": len(mock_pdf_bytes), "data": mock_pdf_bytes, "ref": staged_doc}]
            at.session_state["last_audit_view"] = {
                "mode": "single",
                "res": mock_audit_res,
                "selected_llm": "qwen3:1.7b",
                "selected_embed": "BAAI/bge-small-en-v1.5",
                "active_embed_dim": 384,
            }
            at.run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["staged_reg_files"]), 1)

            # Switch Beginner -> Advanced -> Beginner; check files, results, and 0 re-executions
            at.sidebar.radio[0].set_value("advanced").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["staged_reg_files"]), 1)
            self.assertEqual(at.session_state["staged_reg_files"][0]["name"], "eu_directive_upload.pdf")
            all_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("12-month archive exceeds 30-day rule.", all_text)
            self.assertEqual(at.session_state["last_audit_view"]["res"]["audit_id"], 1)

            at.sidebar.radio[0].set_value("beginner").run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["staged_reg_files"]), 1)
            self.assertEqual(at.session_state["last_audit_view"]["res"]["audit_id"], 1)

            spy_single.assert_not_called()
            spy_batch.assert_not_called()

    def test_6_exports_and_certificate_restrictions_both_modes(self):
        """Verify PDF/CSV/JSON downloads and incomplete-audit certificate blocking in Beginner & Advanced."""
        id_ok, id_high_risk, id_insuff = self._seed_diverse_records()

        # Backend eligibility enforcement
        self.assertTrue(audit_db.is_certificate_eligible(audit_db.get_audit_by_id(id_ok, self.db_path))[0])
        self.assertTrue(audit_db.is_certificate_eligible(audit_db.get_audit_by_id(id_high_risk, self.db_path))[0])
        self.assertFalse(audit_db.is_certificate_eligible(audit_db.get_audit_by_id(id_insuff, self.db_path))[0])
        with self.assertRaises(ValueError):
            audit_db.generate_report("pdf", scope="single", audit_id=id_insuff, db_path=self.db_path)

        at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
        at.run()
        at.sidebar.radio[1].set_value("reports").run()
        self.assertFalse(at.exception)

        # Beginner Reports: verify download widgets and INSUFFICIENT_EVIDENCE certificate lock
        beg_dls = at.get("download_button")
        self.assertGreaterEqual(len(beg_dls), 3)
        at.selectbox[0].set_value(id_insuff).run()
        self.assertFalse(at.exception)
        disabled_btns = [b for b in at.button if b.disabled and "Certificate" in b.label]
        self.assertGreaterEqual(len(disabled_btns), 1, "Beginner Reports must block Certificate on INSUFFICIENT_EVIDENCE audit")

        # Advanced Reports: verify same certificate lock + valid download widgets
        at.sidebar.radio[0].set_value("advanced").run()
        self.assertFalse(at.exception)
        at.selectbox[0].set_value(id_insuff).run()
        adv_disabled_btns = [b for b in at.button if b.disabled and "Certificate" in b.label]
        self.assertGreaterEqual(len(adv_disabled_btns), 1, "Advanced Reports must block Certificate on INSUFFICIENT_EVIDENCE audit")

        at.selectbox[0].set_value(id_ok).run()
        adv_dls = [d.label for d in at.get("download_button")]
        self.assertTrue(any("Compliance Certificate" in lbl for lbl in adv_dls))

        # Direct byte/format sanity across PDF, CSV, JSON
        self.assertTrue(audit_db.generate_report("pdf", scope="single", audit_id=id_ok, db_path=self.db_path).startswith(b"%PDF"))
        self.assertIn("Audit ID,Timestamp,Regulation Title", audit_db.generate_report("csv", scope="history", db_path=self.db_path))
        parsed_json = json.loads(audit_db.generate_report("json", scope="history", db_path=self.db_path))
        self.assertEqual(len(parsed_json), 3)

    def test_7_repeated_audits_restart_persistence_and_error_handling(self):
        """E2E validation: repeated Beginner & Advanced audits, DB persistence across restart, & UI error guards."""
        audit_db.init_audit_db(self.db_path)

        def _fake_audit_executor(**kwargs):
            reg_txt = kwargs["regulation_text"]
            if "12 characters" in reg_txt and "email logins only" in reg_txt:
                status = "NON_COMPLIANT"
                reason = "Policy mandates MFA beyond email logins, while password length matches the 12-character requirement."
                findings = [
                    {
                        "source_document": "Company_Employee_and_Data_Policy.pdf",
                        "page_number": 1,
                        "regulatory_provision": "Password must be at least 12 characters",
                        "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                        "is_verified": True,
                        "verification_level": "VERIFIED",
                        "discrepancy": "Policy matches regulation (12 characters required).",
                        "clause_status": "COMPLIANT",
                        "recommended_action": "None",
                    },
                    {
                        "source_document": "Company_Employee_and_Data_Policy.pdf",
                        "page_number": 1,
                        "regulatory_provision": "Multi-factor authentication (MFA) is mandatory for all company email logins only",
                        "exact_quotation": "Multi-factor authentication (MFA) is mandatory for all company email logins, cloud dashboards, and remote VPN access.",
                        "is_verified": True,
                        "verification_level": "VERIFIED",
                        "discrepancy": "Policy applies MFA beyond email logins.",
                        "clause_status": "NON_COMPLIANT",
                        "recommended_action": "Restrict MFA requirement to email logins only.",
                    },
                ]
            elif "90 days" in reg_txt or "every 90 days" in reg_txt:
                status, reason = "COMPLIANT", "Rotation schedule meets requirement."
                findings = [{"source_document": "POL-003-vendor-security.txt", "exact_quotation": "reviewed every 90 days", "is_verified": True, "verification_level": "VERIFIED", "discrepancy": "Meets requirement", "clause_status": "COMPLIANT", "recommended_action": "None"}]
            elif "15 minutes" in reg_txt:
                status, reason = "NON_COMPLIANT", "60-minute VPN timeout exceeds 15-minute rule."
                findings = [{"source_document": "POL-004.pdf", "page_number": 1, "exact_quotation": "60 minutes", "is_verified": True, "verification_level": "VERIFIED", "discrepancy": "60m > 15m", "clause_status": "NON_COMPLIANT", "recommended_action": "Set VPN idle timeout to under 15 minutes."}]
            else:
                status, reason = "INSUFFICIENT_EVIDENCE", "Topic not present in indexed policy corpus."
                findings = []
            aid = audit_db.save_audit_record(
                regulation_text=reg_txt,
                status=status,
                reason=reason,
                findings=findings,
                recommended_action="Review finding." if findings else "None",
                regulation_title=kwargs.get("regulation_title") or "Test Check",
                model_used=kwargs.get("selected_llm", "qwen3:8b"),
                embedding_model=kwargs.get("selected_embed", "BAAI/bge-small-en-v1.5"),
                vector_dim=kwargs.get("active_embed_dim", 384),
                chunks_retrieved=6,
                execution_time_seconds=0.12,
                db_path=self.db_path,
            )
            return {
                "audit_id": aid,
                "regulation_title": kwargs.get("regulation_title") or "Test Check",
                "regulation_text": reg_txt,
                "status": status,
                "structured_res": {"status": status, "reason": reason, "findings": findings, "recommended_action": "None", "limitations": "Review."},
                "verified_findings": findings,
                "evidence_summary": {"total_findings": len(findings), "verified_count": len(findings), "partial_count": 0, "unverified_count": 0, "evidence_confidence_pct": 100.0},
                "retrieved_nodes": [],
                "retrieval_stats": {"unique_documents_scanned": ["POL-003-vendor-security.txt"], "corpus_coverage_pct": 100.0, "chunks_sent_to_llm": 6, "context_truncated": False},
                "raw_response": "{}",
                "timings": {"retrieval_s": 0.02, "llm_s": 0.09, "verify_s": 0.01, "total_s": 0.12},
            }

        import streamlit as st
        st.cache_data.clear()

        with patch("audit_db.seed_mock_history_if_empty"), \
             patch("compliance_core.probe_ollama_status", return_value=(True, True, ["qwen3:8b"])), \
             patch("compliance_core.probe_qdrant_status", return_value=(6, 384)), \
             patch("compliance_core.verify_index_compatibility", return_value=(True, "ok", {"embedding_model": "BAAI/bge-small-en-v1.5", "vector_dim": 384, "documents": ["POL-001.txt"], "document_count": 1})), \
             patch("qdrant_client.QdrantClient", return_value=unittest.mock.MagicMock()), \
             patch("llama_index.core.VectorStoreIndex.from_vector_store", return_value=object()), \
             patch.object(compliance_core.ComplianceAuditEngine, "run_single_audit", side_effect=_fake_audit_executor):

            # 1. Start in Beginner Mode, navigate to audit, submit empty error + 2 repeated audits
            at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
            at.run()
            at.sidebar.radio[1].set_value("audit").run()
            self.assertFalse(at.exception)

            # Empty text error handling (explicitly clear any pre-staged mock regulation text first)
            at.radio(key="beg_input_source_radio").set_value("text").run()
            at.text_area(key="beg_raw_text").set_value("").run()
            at.button(key="btn_beg_run").click().run()
            self.assertFalse(at.exception)
            self.assertTrue(any("upload a document or paste some rules" in e.value.lower() for e in at.error))

            # Repeat audit #1 (COMPLIANT)
            at.text_area(key="beg_raw_text").set_value("Credentials must be reviewed every 90 days.").run()
            at.button(key="btn_beg_run").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.error)
            self.assertEqual(len(audit_db.get_audit_records(db_path=self.db_path)), 1)

            # Repeat audit #2 (Mixed 2-clause: Password COMPLIANT + MFA NON_COMPLIANT in Beginner Mode)
            at.text_area(key="beg_raw_text").set_value(
                "Multi-factor authentication (MFA) is mandatory for all company email logins only\nand password must be atleast 12 characters"
            ).run()
            at.button(key="btn_beg_run").click().run()
            self.assertFalse(at.exception)
            self.assertFalse([e for e in at.error if "could not complete check" in e.value.lower() or "valid emoji" in e.value.lower()])
            beg_md = "\n".join(m.value for m in at.markdown)
            beg_cap = "\n".join(c.value for c in at.caption)
            self.assertIn("Requirements Met", beg_md)
            self.assertIn("Issues Found", beg_md)
            self.assertIn("No changes needed", beg_cap)
            self.assertEqual(len(audit_db.get_audit_records(db_path=self.db_path)), 2)

            # 2. Switch to Advanced Mode, verify mixed 2-clause badges, then run audit #3 (INSUFFICIENT_EVIDENCE)
            at.sidebar.radio[0].set_value("advanced").run()
            self.assertFalse(at.exception)
            at.radio(key="adv_input_source_radio").set_value("text").run()
            at.text_area(key="adv_raw_text").set_value(
                "Multi-factor authentication (MFA) is mandatory for all company email logins only\nand password must be atleast 12 characters"
            ).run()
            at.button(key="btn_unified_run").click().run()
            self.assertFalse(at.exception)
            adv_md = "\n".join(m.value for m in at.markdown)
            self.assertIn("✓ COMPLIANT", adv_md)
            self.assertIn("✕ NON-COMPLIANT", adv_md)
            self.assertIn("None (policy satisfies this requirement)", adv_md)

            at.text_area(key="adv_raw_text").set_value("Quantum lattice key exchange mandate.").run()
            at.button(key="btn_unified_run").click().run()
            self.assertFalse(at.exception)
            self.assertFalse(at.error)
            records_before_restart = audit_db.get_audit_records(db_path=self.db_path)
            self.assertEqual(len(records_before_restart), 4)
            self.assertEqual({r["status"] for r in records_before_restart}, {"COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_EVIDENCE"})

            # 3. Simulate full application restart (fresh AppTest session) & verify DB + Mode persistence
            at_restart = AppTest.from_file("ai_studio_code.py", default_timeout=45)
            at_restart.run()
            self.assertFalse(at_restart.exception)
            self.assertEqual(at_restart.session_state["interface_mode"], "advanced")
            md_restart = "\n".join(m.value for m in at_restart.markdown)
            self.assertIn("Credentials must be reviewed every 90 days", md_restart)
            self.assertEqual(len(audit_db.get_audit_records(db_path=self.db_path)), 4)

        # 4. Unreachable Ollama + Invalid URL error handling across Beginner & Advanced views
        st.cache_data.clear()
        with patch("audit_db.seed_mock_history_if_empty"), \
             patch("compliance_core.probe_ollama_status", return_value=(False, False, [])), \
             patch("compliance_core.probe_qdrant_status", return_value=(0, None)):
            at_err = AppTest.from_file("ai_studio_code.py", default_timeout=45)
            at_err.run()
            self.assertFalse(at_err.exception)
            # Advanced audit run button disabled safely & invalid URL flags sidebar warning
            at_err.sidebar.radio[0].set_value("advanced").run()
            at_err.sidebar.radio[1].set_value("audit").run()
            self.assertFalse(at_err.exception)
            self.assertTrue(at_err.button(key="btn_unified_run").disabled)
            at_err.sidebar.text_input(key="ollama_base_url").set_value("file:///invalid-endpoint").run()
            self.assertFalse(at_err.exception)
            self.assertTrue(any("http://" in w.value for w in at_err.sidebar.warning))

            # Beginner mode health & audit handle offline/error cleanly too
            at_err.sidebar.radio[0].set_value("beginner").run()
            at_err.sidebar.radio[1].set_value("audit").run()
            self.assertFalse(at_err.exception)
            self.assertTrue(at_err.button(key="btn_beg_run").disabled)
            at_err.sidebar.radio[1].set_value("health").run()
            self.assertFalse(at_err.exception)
        st.cache_data.clear()

    def test_8_clean_demo_startup_no_sample_policies_or_dummy_db(self):
        """Fresh startup must leave policies & SQLite empty and default to document upload."""
        fresh_policies = os.path.join(self.temp_dir, "fresh_policies")
        fresh_qdrant = os.path.join(self.temp_dir, "fresh_qdrant")

        with patch.object(ai_studio_code, "POLICIES_DIR", fresh_policies), \
             patch.object(ai_studio_code, "QDRANT_DB_PATH", fresh_qdrant):
            ai_studio_code.initialize_directories()

            self.assertTrue(os.path.isdir(fresh_policies))
            self.assertEqual(os.listdir(fresh_policies), [])
            self.assertTrue(os.path.isdir(fresh_qdrant))
            self.assertTrue(os.path.exists(self.db_path))
            self.assertEqual(audit_db.get_audit_records(db_path=self.db_path), [])

            import streamlit as st
            st.cache_data.clear()
            with patch("compliance_core.probe_ollama_status", return_value=(True, True, ["qwen3:8b"])), \
                 patch("compliance_core.probe_qdrant_status", return_value=(0, 384)), \
                 patch("compliance_core.verify_index_compatibility", return_value=(True, "ok", {"embedding_model": "BAAI/bge-small-en-v1.5", "vector_dim": 384, "documents": [], "document_count": 0})), \
                 patch("qdrant_client.QdrantClient", return_value=unittest.mock.MagicMock()):
                at = AppTest.from_file("ai_studio_code.py", default_timeout=45)
                at.run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["staged_input_mode"], "files")
                self.assertEqual(at.session_state["staged_raw_text"], "")

                at.sidebar.radio[1].set_value("audit").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.radio(key="beg_input_source_radio").value, "files")
                self.assertTrue(at.button(key="btn_beg_run").disabled)

                at.sidebar.radio[0].set_value("advanced").run()
                self.assertFalse(at.exception)
                self.assertEqual(at.radio(key="adv_input_source_radio").value, "files")
                self.assertTrue(at.button(key="btn_unified_run").disabled)
            st.cache_data.clear()


if __name__ == "__main__":
    unittest.main()
