import json
import urllib.request

req = urllib.request.Request(
    "http://localhost:11434/api/generate",
    data=json.dumps({"model": "qwen3:1.7b", "prompt": "Hello! Reply with JSON: {\"status\": \"OK\"}", "stream": False}).encode('utf-8'),
    headers={"Content-Type": "application/json"}
)

with urllib.request.urlopen(req, timeout=30) as resp:
    res = json.loads(resp.read().decode('utf-8'))
    print("Ollama direct response:", res.get("response"))
