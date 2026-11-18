import os
import sys
import unittest
import tempfile
import shutil

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import ai_studio_code


class TestComplianceEngine(unittest.TestCase):

    def test_sanitize_filename(self):
        """Test filename sanitization against path traversal and dangerous characters."""
        self.assertEqual(ai_studio_code.sanitize_filename("valid_policy.txt"), "valid_policy.txt")
        self.assertEqual(ai_studio_code.sanitize_filename("../../etc/passwd"), "passwd")
        self.assertEqual(ai_studio_code.sanitize_filename("..\\..\\windows\\system32\\cmd.exe"), "cmd.exe")
        self.assertEqual(ai_studio_code.sanitize_filename("policy name with spaces & symbols!.pdf"), "policy_name_with_spaces___symbols_.pdf")
        self.assertEqual(ai_studio_code.sanitize_filename(".hidden_file.md"), "hidden_file.md")

    def test_format_file_size(self):
        """Test format_file_size across KB, MB, and GB boundaries."""
        self.assertEqual(ai_studio_code.format_file_size(512), "0.5 KB")
        self.assertEqual(ai_studio_code.format_file_size(1024 * 1024 * 5), "5.0 MB")
        self.assertEqual(ai_studio_code.format_file_size(1024 * 1024 * 1024 * 2), "2.0 GB")

    def test_extract_text_from_file_txt_and_pdf(self):
        """Test text extraction from disk files and uploaded file-like objects (TXT and PDF)."""
        import io
        from reportlab.pdfgen import canvas

        # 1. Disk TXT file
        temp_dir = tempfile.mkdtemp(prefix="test_extract_")
        try:
            txt_path = os.path.join(temp_dir, "sample_reg.txt")
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("Section 1: Data must be wiped in 30 days.\nSection 2: Regular audits required.")

            extracted = ai_studio_code.extract_text_from_file(txt_path)
            self.assertIn("Section 1: Data must be wiped in 30 days.", extracted)
            self.assertIn("Section 2: Regular audits required.", extracted)

            # 2. Disk PDF file via ReportLab
            pdf_path = os.path.join(temp_dir, "sample_reg.pdf")
            c = canvas.Canvas(pdf_path)
            c.drawString(100, 750, "Regulatory Directive 2026/EU: AI Model Transparency Requirements")
            c.save()

            extracted_pdf = ai_studio_code.extract_text_from_file(pdf_path)
            self.assertIn("Regulatory Directive 2026/EU", extracted_pdf)
            self.assertIn("AI Model Transparency Requirements", extracted_pdf)

            # 3. Stream/Uploaded File-like Object (TXT)
            class MockUploadedFile(io.BytesIO):
                def __init__(self, data: bytes, name: str):
                    super().__init__(data)
                    self.name = name
                    self.size = len(data)

            txt_stream = MockUploadedFile(b"Statute 99: Data breaches must be reported in 72 hours.", name="gdpr_art33.txt")
            extracted_stream = ai_studio_code.extract_text_from_file(txt_stream)
            self.assertIn("Statute 99: Data breaches must be reported in 72 hours.", extracted_stream)

            # 4. Stream/Uploaded File-like Object (PDF)
            pdf_buf = io.BytesIO()
            c2 = canvas.Canvas(pdf_buf)
            c2.drawString(100, 750, "HIPAA Security Rule: Encryption at Rest Mandate")
            c2.save()
            pdf_buf.seek(0)
            pdf_stream = MockUploadedFile(pdf_buf.getvalue(), name="hipaa_rule.pdf")

            extracted_pdf_stream = ai_studio_code.extract_text_from_file(pdf_stream)
            self.assertIn("HIPAA Security Rule", extracted_pdf_stream)
            self.assertIn("Encryption at Rest Mandate", extracted_pdf_stream)
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_embedding_model_validation(self):
        """Test embedding validation with valid and invalid model names."""
        model, dim, err = ai_studio_code.validate_and_load_embedding_model("BAAI/bge-small-en-v1.5")
        self.assertIsNone(err)
        self.assertIsNotNone(model)
        self.assertEqual(dim, 384)

        # Invalid model
        bad_model, bad_dim, bad_err = ai_studio_code.validate_and_load_embedding_model("nonexistent_model_xyz_123")
        self.assertIsNotNone(bad_err)
        self.assertIsNone(bad_model)

    def test_json_parsing_resilience(self):
        """Test clean_and_parse_json across various edge cases."""
        # 1. Valid modern schema
        valid_json = """{
            "status": "NON_COMPLIANT",
            "reason": "Policy violates 30-day deletion rule.",
            "findings": [
                {
                    "source_document": "data_retention_policy.txt",
                    "exact_quotation": "data will be soft-deleted and archived for 12 months",
                    "regulatory_provision": "Section 4.1",
                    "discrepancy": "Archives for 12 months instead of 30 days.",
                    "recommended_action": "Purge within 30 days.",
                    "confidence_assessment": "High"
                }
            ],
            "recommended_action": "Update retention policy.",
            "limitations": "Automated review."
        }"""
        res = ai_studio_code.clean_and_parse_json(valid_json)
        self.assertEqual(res["status"], "NON_COMPLIANT")
        self.assertEqual(len(res["findings"]), 1)
        self.assertEqual(res["findings"][0]["regulatory_provision"], "Section 4.1")

        # 2. Markdown wrapped with <think> tag
        think_json = "<think>Analyzing policy...</think>\n```json\n{\"status\": \"COMPLIANT\", \"reason\": \"All good\"}\n```"
        res_think = ai_studio_code.clean_and_parse_json(think_json)
        self.assertEqual(res_think["status"], "COMPLIANT")

        # 3. Insufficient evidence status
        insuff = "{\"status\": \"INSUFFICIENT_EVIDENCE\", \"reason\": \"No data retention details present.\"}"
        res_insuff = ai_studio_code.clean_and_parse_json(insuff)
        self.assertEqual(res_insuff["status"], "INSUFFICIENT_EVIDENCE")

        # 4. Empty or malformed input
        res_empty = ai_studio_code.clean_and_parse_json("")
        self.assertEqual(res_empty["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("empty", res_empty["reason"].lower())

        res_malformed = ai_studio_code.clean_and_parse_json("This is not JSON at all.")
        self.assertEqual(res_malformed["status"], "INSUFFICIENT_EVIDENCE")
        self.assertIn("could not be parsed", res_malformed["reason"])

    def test_evidence_verification(self):
        """Test that quoted passages are verified against source context."""
        class MockNode:
            def __init__(self, text):
                self.text = text
            def get_content(self):
                return self.text

        nodes = [
            MockNode("Customer personal data will be soft-deleted and archived for 12 months in secondary storage."),
            MockNode("Marketing emails may be sent indefinitely unless the customer actively opts out.")
        ]

        findings = [
            {
                "exact_quotation": "soft-deleted and archived for 12 months",
                "discrepancy": "Violates 30 days"
            },
            {
                "exact_quotation": "Customers will be charged a penalty of $500 upon departure", # Fabricated quotation
                "discrepancy": "Unlawful fine"
            },
            {
                "exact_quotation": "None",
                "discrepancy": "No violation"
            }
        ]

        verified = ai_studio_code.verify_finding_evidence(findings, nodes)
        self.assertEqual(len(verified), 3)
        self.assertTrue(verified[0]["is_verified"])
        self.assertFalse(verified[1]["is_verified"])
        self.assertIn("UNVERIFIED", verified[1]["verification_note"])
        self.assertTrue(verified[2]["is_verified"])

    def test_index_metadata_lifecycle(self):
        """Test persistent index metadata creation, loading, and compatibility checks."""
        temp_dir = tempfile.mkdtemp(prefix="test_meta_")
        orig_path = ai_studio_code.QDRANT_DB_PATH
        orig_file = ai_studio_code.INDEX_METADATA_FILE
        try:
            ai_studio_code.QDRANT_DB_PATH = temp_dir
            ai_studio_code.INDEX_METADATA_FILE = os.path.join(temp_dir, "index_metadata.json")

            # Initially no metadata
            self.assertIsNone(ai_studio_code.load_index_metadata())

            # Save metadata
            ai_studio_code.save_index_metadata("BAAI/bge-small-en-v1.5", 384, 2, ["doc1.txt", "doc2.md"])
            meta = ai_studio_code.load_index_metadata()
            self.assertIsNotNone(meta)
            self.assertEqual(meta["embedding_model"], "BAAI/bge-small-en-v1.5")
            self.assertEqual(meta["vector_dim"], 384)
            self.assertEqual(meta["document_count"], 2)
            self.assertIn("doc1.txt", meta["documents"])
        finally:
            ai_studio_code.QDRANT_DB_PATH = orig_path
            ai_studio_code.INDEX_METADATA_FILE = orig_file
            shutil.rmtree(temp_dir, ignore_errors=True)


    def test_render_compliance_report_normal(self):
        """Test render_compliance_report execution with normal structured response."""
        from unittest.mock import patch, MagicMock

        normal_res = {
            "status": "NON_COMPLIANT",
            "reason": "Policy permits 5-year retention, which exceeds 30 days.",
            "findings": [
                {
                    "source_document": "data_retention_policy.txt",
                    "exact_quotation": "archived for 12 months",
                    "regulatory_provision": "Section 4.1: Right to be Forgotten",
                    "discrepancy": "Retention exceeds 30-day requirement.",
                    "recommended_action": "Reduce archive duration to 30 days.",
                    "confidence_assessment": "High"
                }
            ],
            "recommended_action": "Update policy deletion timetable.",
            "limitations": "Requires legal counsel review."
        }

        verified_findings = [
            {
                **normal_res["findings"][0],
                "is_verified": True,
                "verification_note": "Verified in retrieved source policy context."
            }
        ]

        # Ensure render_compliance_report runs without error
        with patch("streamlit.container", return_value=MagicMock()), \
             patch("streamlit.error") as mock_err, \
             patch("streamlit.write"), \
             patch("streamlit.caption"), \
             patch("streamlit.info"):
            ai_studio_code.render_compliance_report(
                structured_res=normal_res,
                verified_findings=verified_findings,
                selected_llm="qwen3:8b",
                selected_embed="BAAI/bge-small-en-v1.5",
                active_embed_dim=384
            )
            mock_err.assert_called_with("⚠️ Audit Verdict: NON-COMPLIANT")

    def test_render_compliance_report_malformed(self):
        """Test render_compliance_report with malformed or missing fields."""
        from unittest.mock import patch, MagicMock

        # Missing findings, empty strings, missing fields
        malformed_res = {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": "Incomplete output from model."
        }

        with patch("streamlit.container", return_value=MagicMock()), \
             patch("streamlit.warning") as mock_warn, \
             patch("streamlit.write"), \
             patch("streamlit.caption"), \
             patch("streamlit.info") as mock_info:
            ai_studio_code.render_compliance_report(
                structured_res=malformed_res,
                verified_findings=[],
                selected_llm="qwen3:8b",
                selected_embed="BAAI/bge-small-en-v1.5",
                active_embed_dim=None
            )
            mock_warn.assert_called_with("⚠️ Audit Verdict: INSUFFICIENT EVIDENCE")
            mock_info.assert_any_call("Incomplete output from model.")


if __name__ == "__main__":
    unittest.main()

