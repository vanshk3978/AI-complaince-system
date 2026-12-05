"""Unit tests for audit_db.py module."""

import os
import tempfile
import unittest
import json
import audit_db


class TestAuditDB(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_audit_history.db")
        audit_db.init_audit_db(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_init_and_save_record(self):
        record_id = audit_db.save_audit_record(
            regulation_text="Test regulation text",
            status="NON_COMPLIANT",
            reason="Violation of rule",
            findings=[
                {
                    "source_document": "POL-001.txt",
                    "exact_quotation": "Retain for 5 years",
                    "regulatory_provision": "Sec 1",
                    "discrepancy": "Mismatch",
                    "recommended_action": "Update",
                }
            ],
            recommended_action="Fix policy",
            regulation_title="Test Title",
            model_used="qwen3:1.7b",
            embedding_model="BAAI/bge-small-en-v1.5",
            vector_dim=384,
            chunks_retrieved=2,
            execution_time_seconds=1.234,
            db_path=self.db_path,
        )
        self.assertGreater(record_id, 0)

        record = audit_db.get_audit_by_id(record_id, db_path=self.db_path)
        self.assertIsNotNone(record)
        self.assertEqual(record["status"], "NON_COMPLIANT")
        self.assertEqual(record["regulation_title"], "Test Title")
        self.assertEqual(len(record["findings"]), 1)
        self.assertEqual(record["findings"][0]["source_document"], "POL-001.txt")
        self.assertIn("POL-001.txt", record["policy_sources"])

    def test_filter_and_search(self):
        audit_db.save_audit_record(
            regulation_text="Privacy Act 2026",
            status="NON_COMPLIANT",
            reason="Retention issue",
            regulation_title="Privacy Title",
            db_path=self.db_path,
        )
        audit_db.save_audit_record(
            regulation_text="Security Act 2025",
            status="COMPLIANT",
            reason="Satisfies MFA",
            regulation_title="Security Title",
            db_path=self.db_path,
        )

        all_records = audit_db.get_audit_records(status_filter="ALL", db_path=self.db_path)
        self.assertEqual(len(all_records), 2)

        non_comp = audit_db.get_audit_records(status_filter="NON_COMPLIANT", db_path=self.db_path)
        self.assertEqual(len(non_comp), 1)
        self.assertEqual(non_comp[0]["status"], "NON_COMPLIANT")

        search_res = audit_db.get_audit_records(search_query="Privacy", db_path=self.db_path)
        self.assertEqual(len(search_res), 1)
        self.assertEqual(search_res[0]["regulation_title"], "Privacy Title")

    def test_health_score_calculation(self):
        # Initial empty
        stats_empty = audit_db.calculate_health_score(db_path=self.db_path)
        self.assertEqual(stats_empty["total_audits"], 0)
        self.assertEqual(stats_empty["health_score_pct"], 100.0)

        # 3 compliant, 1 non-compliant => 75%
        for _ in range(3):
            audit_db.save_audit_record(
                regulation_text="Compliant Reg",
                status="COMPLIANT",
                reason="Good",
                db_path=self.db_path,
            )
        audit_db.save_audit_record(
            regulation_text="Bad Reg",
            status="NON_COMPLIANT",
            reason="Violation",
            findings=[{"source_document": "POL-001.txt"}],
            db_path=self.db_path,
        )

        stats = audit_db.calculate_health_score(db_path=self.db_path)
        self.assertEqual(stats["total_audits"], 4)
        self.assertEqual(stats["compliant_count"], 3)
        self.assertEqual(stats["non_compliant_count"], 1)
        self.assertEqual(stats["health_score_pct"], 75.0)
        self.assertEqual(len(stats["high_risk_policies"]), 1)
        self.assertEqual(stats["high_risk_policies"][0]["policy"], "POL-001.txt")

    def test_export_csv_and_json(self):
        audit_db.save_audit_record(
            regulation_text="Export test regulation",
            status="COMPLIANT",
            reason="Testing exports",
            regulation_title="Export Test",
            db_path=self.db_path,
        )
        csv_data = audit_db.export_audits_csv(db_path=self.db_path)
        self.assertIn("Audit ID,Timestamp,Regulation Title", csv_data)
        self.assertIn("Export Test", csv_data)

        json_data = audit_db.export_audits_json(db_path=self.db_path)
        parsed = json.loads(json_data)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["regulation_title"], "Export Test")

    def test_csv_formula_injection_sanitization(self):
        audit_db.save_audit_record(
            regulation_text="Formula injection payload",
            status="NON_COMPLIANT",
            reason="+SUM(A1:A2)",
            recommended_action="-cmd|'/C calc'!A0",
            regulation_title="=HYPERLINK(\"http://evil\",\"click\")",
            db_path=self.db_path,
        )
        csv_data = audit_db.export_audits_csv(db_path=self.db_path)
        self.assertIn("'=HYPERLINK", csv_data)
        self.assertIn("'+SUM(A1:A2)", csv_data)
        self.assertIn("'-cmd", csv_data)

    def test_export_pdf(self):
        audit_id = audit_db.save_audit_record(
            regulation_text="PDF export regulation test",
            status="NON_COMPLIANT",
            reason="Testing PDF generation",
            findings=[{
                "source_document": "POL-001.txt",
                "exact_quotation": "Quoted policy snippet",
                "regulatory_provision": "Section 4.1",
                "discrepancy": "Discrepancy found",
                "recommended_action": "Fix discrepancy"
            }],
            recommended_action="Update policy immediately",
            regulation_title="PDF Test Title",
            db_path=self.db_path,
        )
        # Test single audit PDF
        single_pdf = audit_db.export_single_audit_pdf(audit_id, db_path=self.db_path)
        self.assertIsInstance(single_pdf, bytes)
        self.assertGreater(len(single_pdf), 1000)
        self.assertTrue(single_pdf.startswith(b"%PDF"))

        # Test multi-audit PDF
        multi_pdf = audit_db.export_audits_pdf(db_path=self.db_path)
        self.assertIsInstance(multi_pdf, bytes)
        self.assertGreater(len(multi_pdf), 1000)
        self.assertTrue(multi_pdf.startswith(b"%PDF"))

    def test_delete_and_clear(self):
        rec_id = audit_db.save_audit_record(
            regulation_text="To be deleted",
            status="COMPLIANT",
            reason="Will delete",
            db_path=self.db_path,
        )
        self.assertTrue(audit_db.delete_audit_record(rec_id, db_path=self.db_path))
        self.assertIsNone(audit_db.get_audit_by_id(rec_id, db_path=self.db_path))

        audit_db.save_audit_record(
            regulation_text="Another",
            status="COMPLIANT",
            reason="Another",
            db_path=self.db_path,
        )
        deleted_count = audit_db.clear_all_audits(db_path=self.db_path)
        self.assertEqual(deleted_count, 1)
        self.assertEqual(len(audit_db.get_audit_records(db_path=self.db_path)), 0)

    def test_unified_reporting_and_batch_ids(self):
        """Test Unified Reporting System across single, batch IDs, and filtered history scopes."""
        id1 = audit_db.save_audit_record(
            regulation_text="Clause 1: Erasure in 30 days",
            status="NON_COMPLIANT",
            reason="Soft-deleted 12 months",
            findings=[{"source_document": "POL-001.txt", "is_verified": True, "exact_quotation": "12 months", "discrepancy": "Too long"}],
            regulation_title="Batch Clause 1",
            db_path=self.db_path,
        )
        id2 = audit_db.save_audit_record(
            regulation_text="Clause 2: MFA required",
            status="COMPLIANT",
            reason="MFA enforced",
            findings=[{"source_document": "POL-003.txt", "is_verified": False, "exact_quotation": "hallucinated", "discrepancy": "None"}],
            regulation_title="Batch Clause 2",
            db_path=self.db_path,
        )
        _id3 = audit_db.save_audit_record(
            regulation_text="Unrelated Historical Audit",
            status="COMPLIANT",
            reason="Old audit",
            regulation_title="Old Audit",
            db_path=self.db_path,
        )

        # Verify batch retrieval by exact IDs excludes _id3
        batch_recs = audit_db.get_audit_records_by_ids([id1, id2], db_path=self.db_path)
        self.assertEqual([r["id"] for r in batch_recs], [id2, id1])

        # Health score includes risk_share_pct & evidence verification rate (1 verified / 2 total = 50.0%)
        stats = audit_db.calculate_health_score(db_path=self.db_path)
        self.assertEqual(stats["evidence_verified_count"], 1)
        self.assertEqual(stats["evidence_unverified_count"], 1)
        self.assertEqual(stats["evidence_verification_rate_pct"], 50.0)
        self.assertEqual(stats["high_risk_policies"][0]["risk_share_pct"], 100.0)

        # Single scope across PDF, CSV, JSON
        self.assertTrue(audit_db.generate_report("pdf", scope="single", audit_id=id1, db_path=self.db_path).startswith(b"%PDF"))
        single_csv = audit_db.generate_report("csv", scope="single", audit_id=id1, db_path=self.db_path)
        self.assertIn("Batch Clause 1", single_csv)
        self.assertNotIn("Old Audit", single_csv)
        single_json = json.loads(audit_db.generate_report("json", scope="single", audit_id=id1, db_path=self.db_path))
        self.assertEqual(len(single_json), 1)

        # Batch scope across PDF, CSV, JSON
        batch_pdf = audit_db.generate_report("pdf", scope="batch", audit_ids=[id1, id2], report_title="Test Batch", db_path=self.db_path)
        self.assertTrue(batch_pdf.startswith(b"%PDF"))
        batch_csv = audit_db.generate_report("csv", scope="batch", audit_ids=[id1, id2], db_path=self.db_path)
        self.assertIn("Batch Clause 1", batch_csv)
        self.assertIn("Batch Clause 2", batch_csv)
        self.assertNotIn("Old Audit", batch_csv)

        with self.assertRaises(ValueError):
            audit_db.generate_report("xml", scope="history", db_path=self.db_path)

    def test_certificate_eligibility_and_adversarial_pdf_exports(self):
        """Regression test: reject certificates for incomplete/failed audits & prevent ReportLab LayoutError."""
        # 1. Incomplete / INSUFFICIENT_EVIDENCE audit must be rejected for certificate generation
        id_insuff = audit_db.save_audit_record(
            regulation_text="Maritime Shipping Act",
            status="INSUFFICIENT_EVIDENCE",
            reason="No policy context covers maritime vessels.",
            regulation_title="Maritime Check",
            db_path=self.db_path,
        )
        rec_insuff = audit_db.get_audit_by_id(id_insuff, db_path=self.db_path)
        eligible, _ = audit_db.is_certificate_eligible(rec_insuff)
        self.assertFalse(eligible)
        with self.assertRaises(ValueError):
            audit_db.export_single_audit_pdf(id_insuff, db_path=self.db_path)

        # 2. Failed/parse error audit must also be rejected
        id_failed = audit_db.save_audit_record(
            regulation_text="Bad parse test",
            status="COMPLIANT",
            reason="Model output could not be parsed as valid JSON: Expecting value",
            db_path=self.db_path,
        )
        eligible_fail, _ = audit_db.is_certificate_eligible(audit_db.get_audit_by_id(id_failed, db_path=self.db_path))
        self.assertFalse(eligible_fail)

        # 3. Huge unbroken text + XML + control chars must build cleanly without ReportLab LayoutError
        huge_text = ("Section 1: <tag> & \"quotes\" \x00\x07\x0b\n" + ("VeryLongUnbrokenToken_" * 300) + "\n") * 15
        id_adv = audit_db.save_audit_record(
            regulation_text=huge_text,
            status="COMPLIANT",
            reason="Verified <compliance> & " + ("longreason " * 500),
            findings=[{"source_document": "POL<1>&.txt", "exact_quotation": "Valid <quote> & text", "regulatory_provision": "Sec 1", "discrepancy": "None", "is_verified": True}],
            recommended_action="Maintain <controls> & " + ("action " * 400),
            regulation_title="Adversarial <XML> & Massive Layout Test",
            db_path=self.db_path,
        )
        single_pdf = audit_db.generate_report("pdf", scope="single", audit_id=id_adv, db_path=self.db_path)
        self.assertTrue(single_pdf.startswith(b"%PDF"))
        hist_pdf = audit_db.generate_report("pdf", scope="history", db_path=self.db_path)
        self.assertTrue(hist_pdf.startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()

