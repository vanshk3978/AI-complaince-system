import os
import sys
import time
import json
import shutil
import tempfile
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import qdrant_client
from qdrant_client.http import models as rest_models
import ai_studio_code

print("="*60)
print("RUNNING PHASE 1 VERIFICATION TESTS")
print("="*60)

# TEST 1: APPLICATION IMPORTS
t0 = time.time()
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

print(f"[PASS] Test 1: Application Imports successful ({time.time()-t0:.2f}s)")

# TEST 2: LOCAL EMBEDDINGS
t0 = time.time()
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
test_text = "Customer personal data must be deleted within 30 days."
vec = embed_model.get_text_embedding(test_text)
assert isinstance(vec, list) and len(vec) == 384, f"Unexpected embedding dimension: {len(vec)}"
print(f"[PASS] Test 2: Local Embedding generated ({len(vec)}-dim, {time.time()-t0:.2f}s)")

# TEST 3: LOCAL QDRANT
t0 = time.time()
temp_qdrant_dir = tempfile.mkdtemp(prefix="test_qdrant_")
client = qdrant_client.QdrantClient(path=temp_qdrant_dir)
test_col = "test_verification_col"

client.create_collection(
    collection_name=test_col,
    vectors_config=rest_models.VectorParams(size=len(vec), distance=rest_models.Distance.COSINE)
)

client.upsert(
    collection_name=test_col,
    points=[
        rest_models.PointStruct(
            id=1,
            vector=vec,
            payload={"text": "We retain customer data for 5 years."}
        )
    ]
)

res = client.query_points(collection_name=test_col, query=vec, limit=1)
assert len(res.points) > 0, "Qdrant query returned empty!"
client.close()
shutil.rmtree(temp_qdrant_dir, ignore_errors=True)
print(f"[PASS] Test 3: Local Qdrant insert and search successful ({time.time()-t0:.2f}s)")

# TEST 4: OLLAMA REACHABILITY
t0 = time.time()
reachable, available, models = ai_studio_code.check_ollama_status("http://localhost:11434", "qwen3:1.7b")
assert reachable, "Ollama not reachable!"
print(f"[PASS] Test 4: Ollama reachable. Installed models: {models} ({time.time()-t0:.2f}s)")

# TEST 5: JSON PARSING
t0 = time.time()
sample_response = """
<think>
Evaluating retention conflict.
</think>
```json
{
  "status": "NON_COMPLIANT",
  "conflicting_text": "We retain data for 5 years.",
  "reason": "Retention exceeds 30-day limit.",
  "recommended_action": "Reduce retention window to 30 days."
}
```
"""
parsed = ai_studio_code.clean_and_parse_json(sample_response)
assert parsed.get("status") == "NON_COMPLIANT", "JSON parsing failed!"
print(f"[PASS] Test 5: Strict JSON cleaning and parsing verified ({time.time()-t0:.2f}s)")

# TEST 6: END-TO-END COMPLIANCE AUDIT
t0 = time.time()
print("Starting Test 6 (End-to-End RAG compliance analysis via local Ollama)...")
from llama_index.core import Settings, VectorStoreIndex, Document, StorageContext, PromptTemplate

llm = Ollama(model="qwen3:1.7b", base_url="http://localhost:11434", request_timeout=300.0)
Settings.llm = llm
Settings.embed_model = embed_model

doc = Document(text="We retain customer personal data for up to 5 years after account termination.")
temp_e2e_dir = tempfile.mkdtemp(prefix="test_e2e_qdrant_")
client_e2e = qdrant_client.QdrantClient(path=temp_e2e_dir)

vector_store = QdrantVectorStore(client=client_e2e, collection_name=test_col)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex.from_documents([doc], storage_context=storage_context)

qa_prompt_tmpl_str = (
    "INTERNAL POLICY CONTEXT:\n{context_str}\n\n"
    "NEWLY PASSED REGULATION:\n{query_str}\n\n"
    "Return valid JSON with keys: status, conflicting_text, reason, recommended_action.\n"
)
qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)
query_engine = index.as_query_engine(similarity_top_k=1)
query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})

res = query_engine.query("Personal data must be deleted within 30 days of receiving a request.")
print("Raw local LLM response:")
print(res.response)
parsed_e2e = ai_studio_code.clean_and_parse_json(res.response)
print("Parsed JSON verdict:", json.dumps(parsed_e2e, indent=2))
assert "status" in parsed_e2e and "reason" in parsed_e2e, "End-to-end response missing required keys!"
client_e2e.close()
shutil.rmtree(temp_e2e_dir, ignore_errors=True)
print(f"[PASS] Test 6: End-to-end compliance analysis completed ({time.time()-t0:.2f}s)")

# TEST 7: PRIVACY & CLOUD VERIFICATION
t0 = time.time()
with open("ai_studio_code.py", "r", encoding="utf-8") as f:
    code = f.read()
for kw in ["GoogleGenAI", "GoogleGenAIEmbedding", "google.generativeai", "openai", "anthropic"]:
    assert kw not in code, f"Found cloud AI keyword '{kw}' in active code!"
print(f"[PASS] Test 7: Zero cloud AI calls verified ({time.time()-t0:.2f}s)")

print("="*60)
print("ALL 7 PHASE 1 VERIFICATION TESTS PASSED SUCCESSFULLY!")
print("="*60)
