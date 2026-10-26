import time
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from llama_index.core import Settings, VectorStoreIndex, PromptTemplate
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
import qdrant_client

reg_text = """Digital Privacy Act of 2026:
Organizations must permanently delete customer data within 2 years of account closure. Soft deletion or archiving beyond 2 years is strictly prohibited."""

prompt_str = (
    "Compare the REGULATION below against the INTERNAL POLICY CONTEXT and return a JSON compliance verdict. "
    "Output raw JSON only.\n\n"
    "INTERNAL POLICY CONTEXT:\n{context_str}\n\n"
    "REGULATION:\n{query_str}\n\n"
    'JSON schema: {"status": "NON_COMPLIANT"|"COMPLIANT"|"INSUFFICIENT_EVIDENCE", "reason": "<2 sentences max>", '
    '"findings": [{"source_document": "<doc>", "exact_quotation": "<quote or None>", "discrepancy": "<text>"}], '
    '"recommended_action": "<text>", "limitations": "Automated screening."}'
)
qa_prompt_tmpl = PromptTemplate(prompt_str)

client = qdrant_client.QdrantClient(path="./qdrant_db")
vector_store = QdrantVectorStore(client=client, collection_name="policies")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.embed_model = embed_model

for model, k in [("qwen3:1.7b", 2), ("qwen3:8b", 2)]:
    print(f"\n--- Testing {model} with top_k={k} ---")
    llm = Ollama(
        model=model,
        base_url="http://localhost:11434",
        request_timeout=120.0,
        context_window=2048,
        keep_alive="30m",
        json_mode=True,
        thinking=False,
        additional_kwargs={
            "num_ctx": 2048,
            "temperature": 0.0,
            "num_predict": 450,
            "top_k": 20,
            "top_p": 0.9,
        }
    )
    Settings.llm = llm
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
    query_engine = index.as_query_engine(
        similarity_top_k=k,
        response_mode=ResponseMode.SIMPLE_SUMMARIZE,
    )
    query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})
    
    t0 = time.perf_counter()
    res = query_engine.query(reg_text)
    dt = time.perf_counter() - t0
    print(f"Time: {dt:.3f}s")
    print(f"Response:\n{res.response[:300]}...")
