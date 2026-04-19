from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import faiss
import pickle
import os
import numpy as np
import requests

# 🔥 IMPORT FROM rag.py
from rag import model, documents, chunk_text

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

index = None


@app.on_event("startup")
def startup_event():
    global index, documents

    print("🚀 Starting AI...")

    if os.path.exists("index.faiss") and os.path.exists("docs.pkl"):
        index = faiss.read_index("index.faiss")

        with open("docs.pkl", "rb") as f:
            documents.extend(pickle.load(f))

        print("⚡ Index loaded")

    else:
        print("❌ Run rag.py first")

    print("✅ Ready")


@app.post("/ask")
def ask_question(data: dict):
    global index, documents

    query = data.get("query", "")

    query_vec = model.encode([query])
    query_vec = np.array(query_vec)

    D, I = index.search(query_vec, k=4)

    contexts = [documents[i] for i in I[0]]

    # 🔥 SAME FILTERING AS rag.py
    query_lower = query.lower()

    if "server" in query_lower:
        contexts = [c for c in contexts if "server.js" in c] or contexts
    elif "api" in query_lower:
        contexts = [c for c in contexts if "api.py" in c] or contexts

    context = "\n\n".join(contexts)[:1800]

    prompt = f"""
You are a coding assistant.

- Focus on relevant file
- Do not mix files
- Use only context

Context:
{context}

Question:
{query}

Answer:
"""

    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "deepseek-coder:6.7b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": 200,
                "temperature": 0.1
            }
        },
        timeout=180
    )

    return {"answer": response.json().get("response", "")}