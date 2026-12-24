import os, requests
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
r = requests.post(
    os.getenv("LLM_API_URL"),
    headers={"Authorization": f"Bearer {os.getenv('LLM_API_KEY')}"},
    json={"model": os.getenv("LLM_MODEL"),
          "messages": [{"role": "user", "content": "Say hello"}]},
    timeout=30,
)
print(r.status_code)
print(r.text[:500])