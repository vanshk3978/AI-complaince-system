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

    def test_unified_input_preparation_and_benchmarks(self):
        """Test unified prepare_regulatory_items across text, multi-clause, 2+ PDFs, and benchmark suites."""
        import io
        from reportlab.pdfgen import canvas
        import compliance_core

        # 1. Multi-clause text via '---'
        multi_txt = "Section 1: Erase in 30 days.\n---\nSection 2: Require MFA."
        items = compliance_core.prepare_regulatory_items("text", raw_text=multi_txt)
        self.assertEqual(len(items), 2)
        self.assertIn("Erase in 30 days", items[0]["text"])

        # 2. Multiple PDFs (individual vs merged)
        class MockUploaded(io.BytesIO):
            def __init__(self, data: bytes, name: str):
                super().__init__(data)
                self.name = name
                self.size = len(data)

        pdf1_buf = io.BytesIO()
        c1 = canvas.Canvas(pdf1_buf)
        c1.drawString(80, 750, "Directive Alpha: Data Deletion 30 days")
        c1.save()
        pdf2_buf = io.BytesIO()
        c2 = canvas.Canvas(pdf2_buf)
        c2.drawString(80, 750, "Directive Beta: Mandatory Supplier MFA")
        c2.save()

        f1 = MockUploaded(pdf1_buf.getvalue(), "alpha.pdf")
        f2 = MockUploaded(pdf2_buf.getvalue(), "beta.pdf")

        indiv_items = compliance_core.prepare_regulatory_items("files", uploaded_files=[f1, f2], multi_file_strategy="individual")
        self.assertEqual(len(indiv_items), 2)
        self.assertEqual(indiv_items[0]["source_name"], "alpha.pdf")
        self.assertIn("Directive Alpha", indiv_items[0]["text"])

        merged_items = compliance_core.prepare_regulatory_items("files", uploaded_files=[f1, f2], multi_file_strategy="merge")
        self.assertEqual(len(merged_items), 1)
        self.assertEqual(merged_items[0]["source_type"], "merged")
        self.assertIn("Directive Alpha", merged_items[0]["text"])
        self.assertIn("Directive Beta", merged_items[0]["text"])

        # 3. Canonical benchmarks shared by Drift & Suite
        drift_presets = compliance_core.get_drift_presets()
        batch_suites = compliance_core.get_batch_suites()
        self.assertEqual(len(drift_presets), len(batch_suites))
        suite_name = next(iter(batch_suites.keys()))
        suite_items = compliance_core.prepare_regulatory_items("suite", suite_name=suite_name)
        self.assertGreaterEqual(len(suite_items), 2)

    def test_hybrid_retrieval_source_attribution_and_unified_audit_engine(self):
        """Test PolicyRetrievalEngine hybrid ranking, source correction, and ComplianceAuditEngine batch/single flows."""
        from types import SimpleNamespace
        import audit_db
        import compliance_core

        class MockNodeWithScore:
            def __init__(self, text: str, score: float, file_name: str):
                self._text = text
                self.score = score
                self.node = SimpleNamespace(metadata={"file_name": file_name})

            def get_content(self):
                return self._text

        n_generic = MockNodeWithScore("Employees must complete annual workplace safety training.", 0.72, "POL-SAFETY.txt")
        n_relevant = MockNodeWithScore(
            "User accounts are soft-deleted and archived for 12 months before purging.",
            0.70,
            "POL-001-data-retention.txt",
        )

        class MockRetriever:
            def retrieve(self, _q):
                return [n_generic, n_relevant]

        class MockIndex:
            def as_retriever(self, similarity_top_k=100):
                self.last_k = similarity_top_k
                return MockRetriever()

        class MockLLM:
            def complete(self, prompt):
                # Ensure attributed context includes explicit [Source: ...] header
                self.last_prompt = prompt
                return SimpleNamespace(
                    text="""{
                        "status": "NON_COMPLIANT",
                        "reason": "Retention archive lasts 12 months instead of 30 days.",
                        "findings": [
                            {
                                "source_document": "Internal Policy Context",
                                "exact_quotation": "soft-deleted and archived for 12 months",
                                "regulatory_provision": "Section 4.1",
                                "discrepancy": "12 months > 30 days",
                                "recommended_action": "Purge in 30 days",
                                "confidence_assessment": "High"
                            },
                            {
                                "source_document": "POL-SAFETY.txt",
                                "exact_quotation": "annual workplace safety training",
                                "regulatory_provision": "Sec 9",
                                "discrepancy": "Unrelated",
                                "recommended_action": "None",
                                "confidence_assessment": "Low"
                            }
                        ],
                        "recommended_action": "Update retention timeline."
                    }"""
                )

        mock_index = MockIndex()
        mock_llm = MockLLM()

        # Verify hybrid ranking puts n_relevant ahead of n_generic due to matching query keywords
        ranked_nodes, stats = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(
            index=mock_index,
            query_text="Soft-deleted user data archived beyond 30 days is prohibited before purging.",
            total_points=2,
        )
        self.assertEqual(mock_index.last_k, 100)
        self.assertEqual(ranked_nodes[0].node.metadata["file_name"], "POL-001-data-retention.txt")
        self.assertEqual(stats["corpus_coverage_pct"], 100.0)

        temp_dir = tempfile.mkdtemp(prefix="test_engine_db_")
        try:
            db_path = os.path.join(temp_dir, "engine_test.db")
            batch_items = [
                {"title": "PDF 1: Privacy", "text": "Delete personal data permanently, no soft-deleted 12 months archive."},
                {"title": "PDF 2: Safety", "text": "Confirm annual workplace safety training."},
            ]
            seen_progress = []
            batch_res = compliance_core.ComplianceAuditEngine.run_batch_audit(
                items=batch_items,
                index=mock_index,
                llm=mock_llm,
                total_indexed_points=2,
                selected_llm="mock-qwen3",
                selected_embed="BAAI/bge-small-en-v1.5",
                active_embed_dim=384,
                progress_callback=lambda s, t, title: seen_progress.append((s, t, title)),
                save_to_db=True,
                db_path=db_path,
            )

            self.assertEqual(len(seen_progress), 2)
            self.assertEqual(batch_res["total_count"], 2)
            self.assertEqual(len(batch_res["audit_ids"]), 2)
            self.assertIn("[Source: POL-001-data-retention.txt]", mock_llm.last_prompt)

            # First finding had generic 'Internal Policy Context'; verify auto-resolution to exact node file!
            f0 = batch_res["results"][0]["verified_findings"][0]
            self.assertTrue(f0["is_verified"])
            self.assertEqual(f0["source_document"], "POL-001-data-retention.txt")
            self.assertEqual(f0["attribution_status"], "auto_resolved")
            self.assertEqual(batch_res["evidence_summary"]["evidence_confidence_pct"], 100.0)

            # Unified export on batch IDs generates valid PDF
            batch_pdf = audit_db.generate_report("pdf", scope="batch", audit_ids=batch_res["audit_ids"], db_path=db_path)
            self.assertTrue(batch_pdf.startswith(b"%PDF"))
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_evidence_verification_numeric_and_negation_guards(self):
        """Regression test: altered numbers/dates and flipped negations must NOT mark citations as verified."""
        from types import SimpleNamespace
        import compliance_core

        nodes = [
            SimpleNamespace(
                get_content=lambda: (
                    "Customer personal data will be soft-deleted and archived for 12 months before purging. "
                    "Vendors must not access production databases without MFA."
                ),
                node=SimpleNamespace(metadata={"file_name": "POL-001.txt"}),
            )
        ]

        findings = [
            # Altered number: 12 months -> 24 months
            {"source_document": "POL-001.txt", "exact_quotation": "soft-deleted and archived for 24 months before purging"},
            # Flipped negation: 'must not ... without' -> 'must ... with'
            {"source_document": "POL-001.txt", "exact_quotation": "Vendors must access production databases with MFA"},
            # Incorrect source filename with valid verbatim quote -> auto-corrected & verified
            {"source_document": "WRONG-POLICY.txt", "exact_quotation": "Vendors must not access production databases without MFA"},
        ]

        res = compliance_core.verify_finding_evidence(findings, nodes)
        self.assertFalse(res[0]["is_verified"])
        self.assertEqual(res[0]["verification_level"], "UNVERIFIED")
        self.assertFalse(res[1]["is_verified"])
        self.assertEqual(res[1]["verification_level"], "UNVERIFIED")
        self.assertTrue(res[2]["is_verified"])
        self.assertEqual(res[2]["source_document"], "POL-001.txt")
        self.assertEqual(res[2]["attribution_status"], "corrected")

    def test_evidence_verification_topical_and_whitespace_normalization(self):
        """Regression test: wrapped multiline punctuation quotes verify cleanly; off-topic/missing breach quotes flag."""
        from types import SimpleNamespace
        import compliance_core

        nodes = [
            SimpleNamespace(
                get_content=lambda: (
                    "- Incident notification obligation: vendor must notify Acme Corp of any\n"
                    "  breach involving Company data within 48 hours of discovery.\n"
                    "3.3 Sub-processor disclosure: Vendors must disclose all sub-processors."
                ),
                node=SimpleNamespace(metadata={"file_name": "POL-003.txt"}),
            )
        ]

        findings = [
            # Wrapped bullet & newline quote should verify as VERIFIED cleanly
            {
                "source_document": "POL-003.txt",
                "exact_quotation": "vendor must notify Acme Corp of any breach involving Company data within 48 hours of discovery.",
                "regulatory_provision": "Vendor Breach SLA",
                "discrepancy": "48 hours exceeds 12-hour breach notice requirement.",
            },
            # Off-topic verbatim quote ("Sub-processor disclosure" cited for MFA requirement) -> downgraded to PARTIAL
            {
                "source_document": "POL-003.txt",
                "exact_quotation": "3.3 Sub-processor disclosure: Vendors must disclose all sub-processors.",
                "regulatory_provision": "Control PR.AC-03: Supplier Multi-Factor Authentication",
                "discrepancy": "No MFA requirement configured.",
            },
            # Non-compliant finding without quotation or omission language -> UNVERIFIED
            {
                "source_document": "POL-003.txt",
                "exact_quotation": "None",
                "regulatory_provision": "Encryption Key Escrow",
                "discrepancy": "Violation detected.",
            },
        ]

        res = compliance_core.verify_finding_evidence(findings, nodes, verdict_status="NON_COMPLIANT")
        self.assertEqual(res[0]["verification_level"], "VERIFIED")
        self.assertTrue(res[0]["topical_support"])
        self.assertEqual(res[1]["verification_level"], "PARTIAL")
        self.assertFalse(res[1]["topical_support"])
        self.assertEqual(res[2]["verification_level"], "UNVERIFIED")
        self.assertFalse(res[2]["is_verified"])

    def test_pdf_policy_ingestion_extracts_clean_text(self):
        """Regression test: ingesting a .pdf policy indexes extracted text, never raw '%PDF-' bytes."""
        import qdrant_client
        from reportlab.pdfgen import canvas
        import compliance_core

        temp_dir = tempfile.mkdtemp(prefix="test_pdf_ingest_")
        try:
            pol_dir = os.path.join(temp_dir, "policies")
            qdr_dir = os.path.join(temp_dir, "qdrant")
            os.makedirs(pol_dir)
            os.makedirs(qdr_dir)

            pdf_path = os.path.join(pol_dir, "POL-ENCRYPT.pdf")
            c = canvas.Canvas(pdf_path)
            c.drawString(72, 750, "Encryption Policy: All portable laptops must enforce AES-256 disk encryption.")
            c.save()

            embed_model, dim, err = compliance_core.load_embedding_model_uncached("BAAI/bge-small-en-v1.5")
            self.assertIsNone(err)
            client = qdrant_client.QdrantClient(path=qdr_dir)
            try:
                num_chunks, files = compliance_core.PolicyRetrievalEngine.ingest_policies(
                    policies_dir=pol_dir,
                    qdrant_client_inst=client,
                    collection_name="test_pdf_pol",
                    embed_model=embed_model,
                    embed_model_name="BAAI/bge-small-en-v1.5",
                    vec_dim=dim,
                    qdrant_db_path=qdr_dir,
                )
                self.assertGreaterEqual(num_chunks, 1)
                self.assertEqual(files, ["POL-ENCRYPT.pdf"])

                from llama_index.core import Settings, VectorStoreIndex
                from llama_index.vector_stores.qdrant import QdrantVectorStore
                Settings.embed_model = embed_model
                idx = VectorStoreIndex.from_vector_store(QdrantVectorStore(client=client, collection_name="test_pdf_pol"))
                ranked, _ = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(idx, "AES-256 disk encryption", num_chunks)
                text_out = ranked[0].get_content()
                self.assertIn("AES-256 disk encryption", text_out)
                self.assertNotIn("%PDF-", text_out)
                # Confirm metadata hybrid telemetry attached cleanly
                self.assertIn("_hybrid_score", ranked[0].node.metadata)
                self.assertEqual(ranked[0].node.metadata.get("page_number"), 1)
            finally:
                client.close()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_multipage_pdf_page_attribution_preservation(self):
        """Regression test: multi-page PDF preserves per-page chunk metadata and page_number citations."""
        import qdrant_client
        from reportlab.pdfgen import canvas
        import compliance_core

        temp_dir = tempfile.mkdtemp(prefix="test_multipage_pdf_")
        try:
            pol_dir = os.path.join(temp_dir, "policies")
            qdr_dir = os.path.join(temp_dir, "qdrant")
            os.makedirs(pol_dir)
            os.makedirs(qdr_dir)

            pdf_path = os.path.join(pol_dir, "POL-MULTIPAGE.pdf")
            c = canvas.Canvas(pdf_path)
            c.drawString(72, 750, "Page 1 VPN Policy: Sessions time out after 60 minutes.")
            c.showPage()
            c.drawString(72, 750, "Page 2 KMS Rotation Policy: Keys rotate every 90 days.")
            c.showPage()
            c.drawString(72, 750, "Page 3 Ransomware SLA: Recovery time objective is 24 hours.")
            c.save()

            embed_model, dim, err = compliance_core.load_embedding_model_uncached("BAAI/bge-small-en-v1.5")
            self.assertIsNone(err)
            client = qdrant_client.QdrantClient(path=qdr_dir)
            try:
                num_chunks, files = compliance_core.PolicyRetrievalEngine.ingest_policies(
                    policies_dir=pol_dir,
                    qdrant_client_inst=client,
                    collection_name="test_mp_pdf",
                    embed_model=embed_model,
                    embed_model_name="BAAI/bge-small-en-v1.5",
                    vec_dim=dim,
                    qdrant_db_path=qdr_dir,
                )
                self.assertEqual(num_chunks, 3)
                self.assertEqual(files, ["POL-MULTIPAGE.pdf"])

                from llama_index.core import Settings, VectorStoreIndex
                from llama_index.vector_stores.qdrant import QdrantVectorStore
                Settings.embed_model = embed_model
                idx = VectorStoreIndex.from_vector_store(QdrantVectorStore(client=client, collection_name="test_mp_pdf"))
                ranked, _ = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(idx, "KMS key rotation 90 days", num_chunks)
                ctx = compliance_core.PolicyRetrievalEngine.format_attributed_context(ranked)
                self.assertIn("[Source: POL-MULTIPAGE.pdf | Page 2]", ctx)
                verified = compliance_core.verify_finding_evidence(
                    [{"source_document": "POL-MULTIPAGE.pdf", "exact_quotation": "Keys rotate every 90 days."}],
                    ranked,
                )
                self.assertEqual(verified[0].get("page_number"), 2)
                self.assertIn("Page 2", verified[0].get("verification_note", ""))
            finally:
                client.close()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_ollama_url_validation(self):
        """Regression test: block invalid/non-HTTP Ollama endpoints safely."""
        import compliance_core

        self.assertTrue(compliance_core.validate_ollama_url("http://localhost:11434")[0])
        self.assertTrue(compliance_core.validate_ollama_url("https://127.0.0.1:11434")[0])
        self.assertFalse(compliance_core.validate_ollama_url("file:///etc/passwd")[0])
        self.assertFalse(compliance_core.validate_ollama_url("   ")[0])
        self.assertEqual(compliance_core.probe_ollama_status("file:///etc/passwd", "qwen3:8b"), (False, False, []))
        with self.assertRaises(ValueError):
            compliance_core.build_ollama_llm("qwen3:8b", "ftp://localhost:11434")

    def test_real_pdf_upload_extraction_retrieval_and_page_citations(self):
        """E2E validation: real PDF upload handler, corrupt/empty rejection, extraction, retrieval & Page 3 citation."""
        import io
        from unittest.mock import patch
        import qdrant_client
        from reportlab.pdfgen import canvas
        from llama_index.core import Settings, VectorStoreIndex
        from llama_index.vector_stores.qdrant import QdrantVectorStore
        import compliance_core
        import ai_studio_code

        temp_dir = tempfile.mkdtemp(prefix="test_real_upload_")
        try:
            pol_dir = os.path.join(temp_dir, "policies")
            q_dir = os.path.join(temp_dir, "qdrant")
            os.makedirs(pol_dir)
            os.makedirs(q_dir)

            buf = io.BytesIO()
            c = canvas.Canvas(buf)
            pages = [
                "Page 1 Section 1.1: Workforce workstations must lock screen after 5 minutes.",
                "Page 2 Section 2.1: Encryption keys are escrowed in FIPS 140-3 Level 3 HSMs.",
                "Page 3 Section 3.1: Ransomware air-gapped recovery snapshots are captured every 6 hours.",
            ]
            for idx_p, body in enumerate(pages, start=1):
                c.drawString(60, 740, f"Uploaded Policy - Page {idx_p}")
                c.drawString(60, 720, body)
                c.showPage()
            c.save()
            valid_pdf_bytes = buf.getvalue()

            class _FakeUpload:
                def __init__(self, name, raw_bytes, file_id):
                    self.name = name
                    self._bio = io.BytesIO(raw_bytes)
                    self.size = len(raw_bytes)
                    self.file_id = file_id

                def seek(self, pos):
                    return self._bio.seek(pos)

                def read(self, n=-1):
                    return self._bio.read(n)

            uploads = [
                _FakeUpload("../../uploaded_cloud_controls.pdf", valid_pdf_bytes, "u1"),
                _FakeUpload("corrupt_payload.pdf", b"%PDF-1.4\n%%invalid-unreadable-stream", "u2"),
                _FakeUpload("empty_doc.pdf", b"", "u3"),
            ]

            with patch.object(ai_studio_code, "POLICIES_DIR", pol_dir), \
                 patch.object(ai_studio_code.st, "session_state", {"processed_policy_uploads": set()}), \
                 patch.object(ai_studio_code.st, "warning") as m_warn, \
                 patch.object(ai_studio_code.st, "error") as m_err, \
                 patch.object(ai_studio_code.st, "info"), \
                 patch.object(ai_studio_code.st, "success") as m_ok:
                ai_studio_code._handle_policy_uploads(uploads, "Rebuild Policy Library")
                m_warn.assert_called_once()
                m_err.assert_called_once()
                m_ok.assert_called_once()

            saved_files = sorted(os.listdir(pol_dir))
            self.assertEqual(saved_files, ["uploaded_cloud_controls.pdf"])

            uploaded_path = os.path.join(pol_dir, "uploaded_cloud_controls.pdf")
            extracted = compliance_core.extract_text_from_file(uploaded_path)
            self.assertIn("air-gapped recovery snapshots are captured every 6 hours", extracted)

            embed_model, vec_dim, emb_err = compliance_core.load_embedding_model_uncached(compliance_core.DEFAULT_EMBEDDING_MODEL)
            self.assertIsNone(emb_err)
            client = qdrant_client.QdrantClient(path=q_dir)
            try:
                num_chunks, files = compliance_core.PolicyRetrievalEngine.ingest_policies(
                    policies_dir=pol_dir,
                    qdrant_client_inst=client,
                    collection_name="test_upload_pdf",
                    embed_model=embed_model,
                    embed_model_name=compliance_core.DEFAULT_EMBEDDING_MODEL,
                    vec_dim=vec_dim,
                    qdrant_db_path=q_dir,
                )
                self.assertEqual(files, ["uploaded_cloud_controls.pdf"])
                self.assertGreaterEqual(num_chunks, 3)

                Settings.embed_model = embed_model
                idx = VectorStoreIndex.from_vector_store(QdrantVectorStore(client=client, collection_name="test_upload_pdf"))
                ranked, _ = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(
                    idx, "ransomware air-gapped recovery snapshots 6 hours", num_chunks
                )
                top_meta = ranked[0].node.metadata
                self.assertEqual(top_meta.get("file_name"), "uploaded_cloud_controls.pdf")
                self.assertEqual(top_meta.get("page_number"), 3)

                ctx = compliance_core.PolicyRetrievalEngine.format_attributed_context(ranked)
                self.assertIn("[Source: uploaded_cloud_controls.pdf | Page 3]", ctx)

                # Deliberately supply wrong source_document to assert algorithmic source correction + Page 3 attribution
                verified = compliance_core.verify_finding_evidence(
                    [{
                        "source_document": "wrong_doc.txt",
                        "exact_quotation": "Ransomware air-gapped recovery snapshots are captured every 6 hours.",
                        "regulatory_provision": "Disaster Recovery Snapshot Cadence",
                    }],
                    ranked,
                    verdict_status="COMPLIANT",
                )
                self.assertTrue(verified[0]["is_verified"])
                self.assertEqual(verified[0]["source_document"], "uploaded_cloud_controls.pdf")
                self.assertEqual(verified[0]["attribution_status"], "corrected")
                self.assertEqual(verified[0]["page_number"], 3)
                self.assertIn("Page 3", verified[0]["verification_note"])
            finally:
                client.close()
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_temporal_unit_normalization_helper(self):
        """Regression test: deterministic duration/cadence conversions across mismatched time units."""
        import compliance_core

        note_mixed = compliance_core.build_temporal_normalization_note(
            "Models exceeding 10% drift must shut down within 24 hours.",
            "Policy Section 5.2 requires model offline re-evaluation within 14 days.\n\n[Source: POL-001]\nUnrelated archive keeps logs for 90 days.",
        )
        self.assertIn("policy 14 days = 336 hours", note_mixed)
        self.assertIn("regulation 24 hours = 1 day", note_mixed)
        self.assertNotIn("90 days", note_mixed)

        # Unrelated topic with zero keyword overlap must emit zero unit bridge (e.g., E09 radiation vs 30-day archive)
        self.assertEqual(
            compliance_core.build_temporal_normalization_note(
                "Clinical nuclear laboratories must file radiation dosimetry records for 30 years.",
                "Customer PII deletion records are kept for 30 days.",
            ),
            "",
        )

        note_cadence = compliance_core.build_temporal_normalization_note(
            "Keys must rotate at least every 180 days.",
            "Keys rotate automatically every 90 days.",
        )
        self.assertIn("at least every 180 days", note_cadence)
        self.assertIn("COMPLIANT", note_cadence)

        # Equal units with no 'at least every' should emit zero extra prompt clutter
        self.assertEqual(
            compliance_core.build_temporal_normalization_note("Notify within 12 hours.", "Notify within 48 hours."),
            "",
        )
        self.assertEqual(compliance_core.build_temporal_normalization_note("Use MFA.", "MFA required."), "")

    def test_mixed_multiclause_verdict_consolidation_combinations(self):
        """Regression test: deterministic consolidation across all COMPLIANT, NON_COMPLIANT & INSUFFICIENT_EVIDENCE mixes."""
        import json
        import compliance_core

        def _f(cls, doc="POL-A.txt", quote="Sample quoted clause.", disc="Matched clause."):
            return {
                "source_document": doc,
                "exact_quotation": quote,
                "regulatory_provision": "Provision X",
                "discrepancy": disc,
                "clause_status": cls,
                "recommended_action": "None" if cls == "COMPLIANT" else "Remediate",
            }

        # Exhaustive 8-case combinations matrix (even when LLM raw status wrongly claims COMPLIANT)
        matrix = [
            ("COMPLIANT", [_f("COMPLIANT"), _f("COMPLIANT")], "COMPLIANT"),
            ("NON_COMPLIANT", [_f("NON_COMPLIANT")], "NON_COMPLIANT"),
            ("COMPLIANT", [_f("COMPLIANT"), _f("NON_COMPLIANT")], "NON_COMPLIANT"),
            ("COMPLIANT", [_f("NON_COMPLIANT"), _f("COMPLIANT")], "NON_COMPLIANT"),
            ("INSUFFICIENT_EVIDENCE", [_f("NON_COMPLIANT"), _f("INSUFFICIENT_EVIDENCE")], "NON_COMPLIANT"),
            ("COMPLIANT", [_f("COMPLIANT"), _f("NON_COMPLIANT"), _f("INSUFFICIENT_EVIDENCE")], "NON_COMPLIANT"),
            ("COMPLIANT", [_f("COMPLIANT"), _f("INSUFFICIENT_EVIDENCE")], "INSUFFICIENT_EVIDENCE"),
            ("INSUFFICIENT_EVIDENCE", [_f("INSUFFICIENT_EVIDENCE")], "INSUFFICIENT_EVIDENCE"),
            ("INSUFFICIENT_EVIDENCE", [], "INSUFFICIENT_EVIDENCE"),
        ]
        for raw_st, findings, expected in matrix:
            raw_json = json.dumps({"status": raw_st, "reason": "Summary.", "findings": findings})
            parsed = compliance_core.clean_and_parse_json(raw_json)
            self.assertEqual(
                parsed["status"], expected,
                f"Failed consolidation for raw={raw_st}, clauses={[x.get('clause_status') for x in findings]}"
            )

    def test_quantitative_and_audit_engine_verdict_consolidation(self):
        """Regression test: numeric/strength contradictions cannot be masked as COMPLIANT; compliant bounds & insufficiency preserved."""
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        import compliance_core
        import audit_db

        # Case 1: Mixed findings where Finding 2 mislabels a shorter retention floor as 'stricter' & raw status claims COMPLIANT
        contradictory_json = json.dumps({
            "findings": [
                {
                    "source_document": "POL-X.txt",
                    "exact_quotation": "Vendor access is revoked within 24 hours.",
                    "regulatory_provision": "Vendor access must be revoked within 24 hours.",
                    "discrepancy": "Meets requirement.",
                    "clause_status": "COMPLIANT",
                },
                {
                    "source_document": "POL-X.txt",
                    "exact_quotation": "Records are archived for 2 years.",
                    "regulatory_provision": "Records must be archived for at least 5 years.",
                    "discrepancy": "is stricter than requirement",
                    "clause_status": "COMPLIANT",
                },
            ],
            "reason": "Revocation passes within 24 hours, archival keeps 2 years.",
            "status": "COMPLIANT",
        })
        res_bad = compliance_core.clean_and_parse_json(contradictory_json)
        self.assertEqual(res_bad["status"], "NON_COMPLIANT")
        self.assertTrue(res_bad["verdict_consolidation"]["overridden"])

        # Case 2: Inverse stricter controls stay COMPLIANT (shorter interval/timeout, longer retention)
        compliant_json = json.dumps({
            "findings": [
                {
                    "source_document": "POL-Y.pdf",
                    "exact_quotation": "Keys rotate automatically every 90 days.",
                    "regulatory_provision": "Master keys must rotate at least every 180 days.",
                    "discrepancy": "More frequent than 180-day ceiling.",
                    "clause_status": "COMPLIANT",
                },
                {
                    "source_document": "POL-Y.pdf",
                    "exact_quotation": "Employee files retained for 7 years.",
                    "regulatory_provision": "Employee files must be retained for at least 5 years.",
                    "discrepancy": "Exceeds 5-year retention minimum.",
                    "clause_status": "COMPLIANT",
                },
            ],
            "reason": "All provisions satisfied.",
            "status": "COMPLIANT",
        })
        res_ok = compliance_core.clean_and_parse_json(compliant_json)
        self.assertEqual(res_ok["status"], "COMPLIANT")
        self.assertFalse(res_ok["verdict_consolidation"]["overridden"])

        # Case 3: Genuine INSUFFICIENT_EVIDENCE (both empty findings and explicit topic-gap finding) preserved
        insuff_explicit = json.dumps({
            "findings": [{
                "source_document": "POL-001.txt",
                "exact_quotation": "None",
                "regulatory_provision": "Specialized maritime ballast water log",
                "discrepancy": "Internal policies do not address maritime operations.",
                "clause_status": "INSUFFICIENT_EVIDENCE",
            }],
            "reason": "No applicable maritime policy present.",
            "status": "INSUFFICIENT_EVIDENCE",
        })
        self.assertEqual(compliance_core.clean_and_parse_json(insuff_explicit)["status"], "INSUFFICIENT_EVIDENCE")

        # Case 3B: Cited internal policy clause violating an omission scope stays NON_COMPLIANT when fallback_status is NON_COMPLIANT
        omission_nc = json.dumps({
            "findings": [{
                "source_document": "POL-002.txt",
                "exact_quotation": "4.1 Customer data requires opt-in consent.",
                "regulatory_provision": "Consent required for customer and synthetic data",
                "discrepancy": "Policy addresses customer data but does not address synthetic data consent.",
            }],
            "reason": "Policy fails full scope.",
            "status": "NON_COMPLIANT",
        })
        self.assertEqual(compliance_core.clean_and_parse_json(omission_nc)["status"], "NON_COMPLIANT")

        # Case 4: Full ComplianceAuditEngine.run_single_audit persistence records consolidated NON_COMPLIANT to DB
        temp_dir = tempfile.mkdtemp(prefix="test_consolidate_db_")
        try:
            db_p = os.path.join(temp_dir, "consolidate.db")
            audit_db.init_audit_db(db_p)
            mock_node = SimpleNamespace(
                node=SimpleNamespace(metadata={"file_name": "POL-X.txt"}, get_content=lambda **kw: "Vendor access is revoked within 24 hours. Records are archived for 2 years."),
                get_content=lambda: "Vendor access is revoked within 24 hours. Records are archived for 2 years.",
                score=0.9,
            )
            mock_llm = SimpleNamespace(
                context_window=6144,
                complete=lambda prompt: SimpleNamespace(text=contradictory_json, raw={"done_reason": "stop"}),
            )
            with patch.object(compliance_core.PolicyRetrievalEngine, "retrieve_and_rank", return_value=([mock_node], {"total_chunks_scanned": 1, "unique_documents_scanned": ["POL-X.txt"]})):
                out = compliance_core.ComplianceAuditEngine.run_single_audit(
                    regulation_text="Revoke within 24h and archive at least 5 years.",
                    regulation_title="Mixed Audit Check",
                    index=object(),
                    llm=mock_llm,
                    total_indexed_points=1,
                    selected_llm="mock-llm",
                    selected_embed="BAAI/bge-small-en-v1.5",
                    active_embed_dim=384,
                    save_to_db=True,
                    db_path=db_p,
                )
            self.assertEqual(out["status"], "NON_COMPLIANT")
            saved = audit_db.get_audit_by_id(out["audit_id"], db_path=db_p)
            self.assertEqual(saved["status"], "NON_COMPLIANT")
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    def test_scalar_upper_limit_and_length_violation_guard(self):
        """Regression test: upper-limit count/length rules (e.g., '10 digits or less') reject larger minimums ('at least 12 characters')."""
        import json
        import compliance_core

        # 1. Exact user-reported failure pattern: title-only regulatory_provision + backwards discrepancy claiming COMPLIANT
        bad_upper_json = json.dumps({
            "findings": [{
                "source_document": "Company_Employee_and_Data_Policy.pdf",
                "page_number": 1,
                "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                "regulatory_provision": "Password length requirement",
                "discrepancy": "Policy requires passwords to be at least 12 characters, while regulation specifies passwords must be 10 digits or less than 10. Policy is longer and thus compliant.",
                "clause_status": "COMPLIANT",
            }],
            "reason": "The internal policy requires passwords to be at least 12 characters, which is longer than the regulation's requirement of 10 digits or less than 10, making it compliant.",
            "status": "COMPLIANT",
        })
        parsed = compliance_core.clean_and_parse_json(
            bad_upper_json,
            regulation_text="Passwords must be 10 digits or less than 10.",
        )
        self.assertEqual(parsed["status"], "NON_COMPLIANT")
        self.assertTrue(parsed["verdict_consolidation"]["overridden"])
        self.assertEqual(parsed["findings"][0]["clause_status"], "NON_COMPLIANT")
        self.assertIn("Quantitative Constraint Violation", parsed["findings"][0]["discrepancy"])

        # 2. Same check even without regulation_text passed (using attribution in discrepancy)
        parsed_no_reg = compliance_core.clean_and_parse_json(bad_upper_json)
        self.assertEqual(parsed_no_reg["status"], "NON_COMPLIANT")

        # 3. Direct strict & inclusive ceiling checks
        for reg_rule in (
            "Passwords must be at most 10 characters.",
            "Passwords must be less than 10 characters.",
            "Passwords must have no more than 12 digits and strictly less than 12 digits.",
        ):
            finding = {
                "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                "regulatory_provision": reg_rule,
                "discrepancy": "Longer password length.",
                "clause_status": "COMPLIANT",
            }
            self.assertEqual(
                compliance_core._detect_quantitative_finding_violation(finding),
                "NON_COMPLIANT",
                f"Failed to flag ceiling breach for: {reg_rule}",
            )

        # 4. Aligned compliant bounds must NOT be flagged (policy >= 12 meets >= 8; policy 8 meets <= 10)
        ok_cases = [
            (
                "Every employee work account must use a unique password that is at least 12 characters long.",
                "Passwords must be at least 8 characters.",
            ),
            (
                "Passwords use 8 characters.",
                "Passwords must be at most 10 characters.",
            ),
            (
                "Passphrases with a minimum length of 16 characters.",
                "Passphrases must be at least 12 characters.",
            ),
        ]
        for pol_q, reg_p in ok_cases:
            self.assertIsNone(
                compliance_core._detect_quantitative_finding_violation({
                    "exact_quotation": pol_q,
                    "regulatory_provision": reg_p,
                    "discrepancy": "Compliant.",
                    "clause_status": "COMPLIANT",
                })
            )

        # 5. Insufficient minimum & '11 length' vs '>= 12' mismatch must be flagged
        self.assertEqual(
            compliance_core._detect_quantitative_finding_violation({
                "exact_quotation": "Passwords must be at least 8 characters long.",
                "regulatory_provision": "Passwords must be at least 12 characters.",
                "discrepancy": "Compliant.",
                "clause_status": "COMPLIANT",
            }),
            "NON_COMPLIANT",
        )
        self.assertEqual(
            compliance_core._detect_quantitative_finding_violation(
                {
                    "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                    "regulatory_provision": "Password length requirement",
                    "discrepancy": "Compliant.",
                    "clause_status": "COMPLIANT",
                },
                regulation_text="the password is of 11 length",
            ),
            "NON_COMPLIANT",
        )

        # 6. Exact 'only' & cross-field consistency: Verdict, Evidence, and Suggestions never contradict each other
        only_json = json.dumps({
            "findings": [{
                "source_document": "Company_Employee_and_Data_Policy.pdf",
                "page_number": 1,
                "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                "regulatory_provision": "Password length requirement",
                "discrepancy": "Policy requires at least 12 characters, while regulation mandates 10 letters only. Policy is more stringent, thus compliant.",
                "recommended_action": "No action required as policy exceeds regulation's minimum.",
                "clause_status": "COMPLIANT",
            }],
            "reason": "The policy requires passwords to be at least 12 characters long, which exceeds 10 letters only. Therefore, the policy is compliant.",
            "recommended_action": "No action required as the policy already meets and exceeds the regulation's password length requirement.",
            "status": "COMPLIANT",
        })
        parsed_only = compliance_core.clean_and_parse_json(
            only_json,
            regulation_text="password must be of 10 characters only",
        )
        self.assertEqual(parsed_only["status"], "NON_COMPLIANT")
        self.assertNotIn("therefore, the policy is compliant", parsed_only["reason"].lower())
        self.assertNotIn("no action required", parsed_only["recommended_action"].lower())
        self.assertNotIn("no action required", parsed_only["findings"][0]["recommended_action"].lower())
        self.assertNotIn("thus compliant", parsed_only["findings"][0]["discrepancy"].lower())

        # Mixed non-compliant qualitative verdict where LLM returned contradictory 'No action required'
        qualitative_mixed = json.dumps({
            "findings": [
                {
                    "source_document": "POL-A.pdf",
                    "exact_quotation": "Access is logged.",
                    "regulatory_provision": "Access logging",
                    "discrepancy": "Meets requirement.",
                    "recommended_action": "None",
                    "clause_status": "COMPLIANT",
                },
                {
                    "source_document": "POL-A.pdf",
                    "exact_quotation": "Customer data is kept unencrypted in staging.",
                    "regulatory_provision": "Staging encryption mandate",
                    "discrepancy": "Staging data violates encryption rule.",
                    "recommended_action": "No action required as policy is compliant.",
                    "clause_status": "NON_COMPLIANT",
                },
            ],
            "reason": "All controls meet requirements and are compliant.",
            "recommended_action": "No action required.",
            "status": "COMPLIANT",
        })
        parsed_qual = compliance_core.clean_and_parse_json(qualitative_mixed)
        self.assertEqual(parsed_qual["status"], "NON_COMPLIANT")
        self.assertNotIn("no action required", parsed_qual["recommended_action"].lower())
        self.assertNotIn("no action required", parsed_qual["findings"][1]["recommended_action"].lower())
        self.assertNotIn("all controls meet requirements", parsed_qual["reason"].lower())

        # 7. Prompt helper reinforces upper-limit caps, exact rules & '11 length' cleanly
        prompt = compliance_core.format_compliance_prompt(
            "[Source: Company_Employee_and_Data_Policy.pdf | Page 1]\nEvery employee work account must use a unique password that is at least 12 characters long.",
            "Passwords must be 10 digits or less than 10.",
        )
        self.assertIn("Upper-Limit Rule:", prompt)
        self.assertIn("MUST be marked NON_COMPLIANT", prompt)

        for exact_q in ("password must be of 10 characters only", "the password is of 11 length"):
            prompt_exact = compliance_core.format_compliance_prompt(
                "[Source: Company_Employee_and_Data_Policy.pdf | Page 1]\nEvery employee work account must use a unique password that is at least 12 characters long.",
                exact_q,
            )
            self.assertIn("Exact-Match Rule:", prompt_exact)
            self.assertIn("MUST be marked NON_COMPLIANT", prompt_exact)

        # 8. Mixed two-clause audit: matching password clause inside failing MFA audit stays COMPLIANT & free of fake remediation
        mixed_mfa_pw = json.dumps({
            "findings": [
                {
                    "source_document": "Company_Employee_and_Data_Policy.pdf",
                    "page_number": 1,
                    "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                    "regulatory_provision": "Password must be at least 12 characters",
                    "discrepancy": "Policy matches regulation (12 characters required).",
                    "recommended_action": "None",
                },
                {
                    "source_document": "Company_Employee_and_Data_Policy.pdf",
                    "page_number": 1,
                    "exact_quotation": "Multi-factor authentication (MFA) is mandatory for all company email logins, cloud dashboards, and remote VPN access.",
                    "regulatory_provision": "Multi-factor authentication (MFA) is mandatory for all company email logins only",
                    "discrepancy": "Policy requires MFA for email, cloud dashboards, and remote VPN access; regulation limits MFA to email logins only. Policy is broader and thus non-compliant.",
                    "recommended_action": "Restrict MFA requirement to email logins only, as per regulation.",
                },
            ],
            "reason": "The policy requires MFA for email, cloud dashboards, and remote VPN access, while the regulation limits MFA to email logins only. The password length requirement matches the regulation.",
            "recommended_action": "Update the policy to restrict MFA requirement to email logins only, as specified in the regulation.",
            "status": "NON_COMPLIANT",
        })
        parsed_mixed_pw = compliance_core.clean_and_parse_json(
            mixed_mfa_pw,
            regulation_text="Multi-factor authentication (MFA) is mandatory for all company email logins only\nand password must be atleast 12 characters",
        )
        self.assertEqual(parsed_mixed_pw["status"], "NON_COMPLIANT")
        self.assertEqual(parsed_mixed_pw["findings"][0]["clause_status"], "COMPLIANT")
        self.assertEqual(parsed_mixed_pw["findings"][0]["recommended_action"], "None")
        self.assertEqual(parsed_mixed_pw["findings"][1]["clause_status"], "NON_COMPLIANT")
        self.assertIn("Restrict MFA", parsed_mixed_pw["findings"][1]["recommended_action"])
        self.assertIn("MFA", parsed_mixed_pw["reason"])

        # 9. Equivalent length typo/unit handling ('atleast 12 length' vs 'at least 12 characters')
        iv_atleast = compliance_core._extract_scalar_intervals("password must be atleast 12 length")
        self.assertEqual(iv_atleast.get("length"), (12.0, False, float("inf"), False))
        prompt_atleast = compliance_core.format_compliance_prompt(
            "[Source: Company_Employee_and_Data_Policy.pdf | Page 1]\nEvery employee work account must use a unique password that is at least 12 characters long.",
            "Multi-factor authentication (MFA) is mandatory for all company email logins only\nand password must be atleast 12 length",
        )
        self.assertNotIn("Exact-Match Rule:", prompt_atleast)

        false_unit_quibble = json.dumps({
            "findings": [
                {
                    "source_document": "Company_Employee_and_Data_Policy.pdf",
                    "page_number": 1,
                    "exact_quotation": "Every employee work account must use a unique password that is at least 12 characters long.",
                    "regulatory_provision": "Password must be at least 12 length",
                    "discrepancy": "Policy states 'at least 12 characters' while regulation specifies 'at least 12 length' (unit mismatch; 'length' is not explicitly defined as 'characters' in the regulation).",
                    "clause_status": "NON_COMPLIANT",
                    "recommended_action": "Update regulation to explicitly define 'length' as 'characters'.",
                },
            ],
            "reason": "Unit mismatch on password length.",
            "recommended_action": "Update regulation wording.",
            "status": "NON_COMPLIANT",
        })
        parsed_quibble = compliance_core.clean_and_parse_json(
            false_unit_quibble,
            regulation_text="and password must be atleast 12 length",
        )
        self.assertEqual(parsed_quibble["status"], "COMPLIANT")
        self.assertEqual(parsed_quibble["findings"][0]["clause_status"], "COMPLIANT")
        self.assertEqual(parsed_quibble["findings"][0]["recommended_action"], "None")


if __name__ == "__main__":
    unittest.main()

