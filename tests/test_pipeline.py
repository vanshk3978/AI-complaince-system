import os
import sys
import json
import shutil
import tempfile
import unittest
import urllib.request

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import qdrant_client
from qdrant_client.http import models as rest_models

# Import functions from ai_studio_code
import ai_studio_code


class TestPhase1LocalPipeline(unittest.TestCase):

    def setUp(self):
        self.ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.model_name = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
        self.embed_model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        self.test_collection = "test_policies_collection"

    def test_1_application_imports(self):
        """Test 1: Verify main application imports without errors."""
        from llama_index.llms.ollama import Ollama
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.vector_stores.qdrant import QdrantVectorStore

        self.assertIsNotNone(ai_studio_code.main)
        self.assertIsNotNone(Ollama)
        self.assertIsNotNone(HuggingFaceEmbedding)
        self.assertIsNotNone(QdrantVectorStore)

    def test_2_local_embedding(self):
        """Test 2: Load local embedding model and generate numeric embedding."""
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name)
        test_text = "Customer personal data must be deleted within 30 days."
        embedding = embed_model.get_text_embedding(test_text)

        self.assertIsInstance(embedding, list)
        self.assertGreater(len(embedding), 0)
        self.assertTrue(all(isinstance(x, (float, int)) for x in embedding))

    def test_3_qdrant_local(self):
        """Test 3: Verify local Qdrant operations and semantic retrieval."""
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name)
        sample_embed = embed_model.get_text_embedding("Customer personal data deletion")
        vec_dim = len(sample_embed)

        temp_dir = tempfile.mkdtemp(prefix="test_qdrant_3_")
        client = qdrant_client.QdrantClient(path=temp_dir)

        client.create_collection(
            collection_name=self.test_collection,
            vectors_config=rest_models.VectorParams(size=vec_dim, distance=rest_models.Distance.COSINE)
        )

        # Insert test point
        client.upsert(
            collection_name=self.test_collection,
            points=[
                rest_models.PointStruct(
                    id=1,
                    vector=sample_embed,
                    payload={"content": "We retain customer personal data for up to 5 years."}
                )
            ]
        )

        # Search
        search_res = client.query_points(
            collection_name=self.test_collection,
            query=sample_embed,
            limit=1
        )
        self.assertGreater(len(search_res.points), 0)
        self.assertIn("content", search_res.points[0].payload)

        # Clean up
        client.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_4_ollama_reachability(self):
        """Test 4: Verify Ollama reachability and local model availability."""
        is_reachable, model_available, models = ai_studio_code.check_ollama_status(self.ollama_url, self.model_name)
        if not is_reachable:
            self.skipTest(f"Ollama local server is not running at {self.ollama_url}. Run 'ollama serve' for live inference tests.")
        self.assertTrue(
            model_available, 
            f"Configured model '{self.model_name}' is not found in Ollama. Available: {models}"
        )

    def test_5_json_parsing(self):
        """Test 5: Verify strict JSON cleaning and parsing function."""
        raw_llm_response = (
            "<think>\n"
            "The internal policy retains customer personal data for 5 years, whereas the regulation demands deletion in 30 days.\n"
            "</think>\n"
            "```json\n"
            "{\n"
            '  "status": "NON_COMPLIANT",\n'
            '  "conflicting_text": "We retain customer personal data for up to 5 years.",\n'
            '  "reason": "Policy permits 5-year retention, violating 30-day mandate.",\n'
            '  "recommended_action": "Update policy to require complete purging within 30 days."\n'
            "}\n"
            "```"
        )

        parsed = ai_studio_code.clean_and_parse_json(raw_llm_response)
        self.assertIsInstance(parsed, dict)
        self.assertEqual(parsed.get("status"), "NON_COMPLIANT")
        self.assertIn("conflicting_text", parsed)
        self.assertIn("reason", parsed)
        self.assertIn("recommended_action", parsed)

    def test_6_end_to_end_compliance(self):
        """Test 6: End-to-end policy -> local embedding -> local Qdrant -> retrieval -> Ollama -> JSON parsing."""
        is_reachable, model_available, _ = ai_studio_code.check_ollama_status(self.ollama_url, self.model_name)
        if not is_reachable or not model_available:
            self.skipTest(f"Ollama local daemon or model '{self.model_name}' is offline. Run 'ollama serve' for live end-to-end test.")

        from llama_index.core import Settings, VectorStoreIndex, Document, StorageContext, PromptTemplate
        from llama_index.llms.ollama import Ollama
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.vector_stores.qdrant import QdrantVectorStore

        # 1. Setup local models
        llm = Ollama(
            model=self.model_name, 
            base_url=self.ollama_url, 
            request_timeout=300.0,
            context_window=4096,
            additional_kwargs={"num_ctx": 4096, "temperature": 0.1}
        )
        embed_model = HuggingFaceEmbedding(model_name=self.embed_model_name)

        Settings.llm = llm
        Settings.embed_model = embed_model

        # 2. Ingest sample policy to test collection
        doc = Document(text="Customer Data Retention: We retain customer personal data for up to 5 years after account termination.")
        temp_dir = tempfile.mkdtemp(prefix="test_qdrant_6_")
        client = qdrant_client.QdrantClient(path=temp_dir)

        vector_store = QdrantVectorStore(client=client, collection_name=self.test_collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        index = VectorStoreIndex.from_documents([doc], storage_context=storage_context)

        # 3. Query engine
        qa_prompt_tmpl_str = (
            "You are an analytical compliance monitoring program.\n"
            "Compare the regulation with the internal policy context.\n\n"
            "INTERNAL POLICY CONTEXT:\n{context_str}\n\n"
            "NEWLY PASSED REGULATION:\n{query_str}\n\n"
            "Return analysis as a JSON object with keys: status, conflicting_text, reason, recommended_action.\n"
        )
        qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

        query_engine = index.as_query_engine(similarity_top_k=1)
        query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})

        regulation_query = "Personal data must be permanently deleted within 30 days of receiving a deletion request."
        response = query_engine.query(regulation_query)

        self.assertIsNotNone(response.response)
        parsed = ai_studio_code.clean_and_parse_json(response.response)

        self.assertIn("status", parsed)
        self.assertIn("conflicting_text", parsed)
        self.assertIn("reason", parsed)
        self.assertIn("recommended_action", parsed)

        # Clean up
        client.close()
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_7_privacy_cloud_verification(self):
        """Test 7: Verify zero active cloud AI API dependencies across core modules."""
        cloud_keywords = ["GoogleGenAI", "GoogleGenAIEmbedding", "google.generativeai", "openai", "anthropic"]
        for fname in ("ai_studio_code.py", "compliance_core.py", "ui_theme.py"):
            with open(fname, "r", encoding="utf-8") as f:
                code = f.read()
            for kw in cloud_keywords:
                self.assertNotIn(
                    kw, code,
                    f"Cloud AI dependency '{kw}' found in active compliance pipeline file '{fname}'!"
                )


if __name__ == "__main__":
    unittest.main()
