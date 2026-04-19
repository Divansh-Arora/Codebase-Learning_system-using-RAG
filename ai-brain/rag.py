import faiss
import os
import pickle
import requests
import numpy as np
from sentence_transformers import SentenceTransformer

# ⚡ Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

documents = []


# 🔥 Chunking
def chunk_text(text, chunk_size=500, overlap=100):
    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + chunk_size]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


# 📁 Load project files (FILE-AWARE)
def load_codebase():
    global documents

    base_folder = "../"

    IGNORE_DIRS = {
        "node_modules", "venv", "__pycache__", ".git",
        "dist", "build", ".next", ".cache"
    }

    IGNORE_FILES = {
        "package-lock.json", "yarn.lock", "requirements.txt"
    }

    IGNORE_EXT = {
        ".log", ".lock", ".env"
    }

    ALLOWED_EXT = {".js", ".jsx", ".ts", ".tsx", ".py"}

    IMPORTANT_FILES = ["server.js", "api.py", "rag.py"]

    important_chunks = []
    normal_chunks = []

    for root, dirs, files in os.walk(base_folder):

        dirs[:] = [d for d in dirs if d not in IGNORE_DIRS]

        for file in files:

            if file in IGNORE_FILES:
                continue

            ext = os.path.splitext(file)[1]

            if ext in IGNORE_EXT or ext not in ALLOWED_EXT:
                continue

            path = os.path.join(root, file)

            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()

                    chunks = chunk_text(content)

                    # 🔥 ADD FILE NAME (CRITICAL FIX)
                    chunks = [f"FILE: {file}\n{chunk}" for chunk in chunks]

                    if file in IMPORTANT_FILES:
                        important_chunks.extend(chunks)
                    else:
                        normal_chunks.extend(chunks)

            except Exception as e:
                print("❌ Error reading:", path, e)

    documents = important_chunks + normal_chunks

    print(f"📊 Total chunks: {len(documents)}")


# 🔍 Create / Load index
def create_index():
    global documents

    if os.path.exists("index.faiss") and os.path.exists("docs.pkl"):
        print("⚡ Loading saved index...")

        index = faiss.read_index("index.faiss")

        with open("docs.pkl", "rb") as f:
            documents = pickle.load(f)

        return index

    print("🚀 Creating embeddings...")

    embeddings = model.encode(documents, show_progress_bar=True)
    embeddings = np.array(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    faiss.write_index(index, "index.faiss")

    with open("docs.pkl", "wb") as f:
        pickle.dump(documents, f)

    print("✅ Index saved")

    return index


# 🤖 Ask
def ask_question(index, query):
    try:
        query_vec = model.encode([query])
        query_vec = np.array(query_vec)

        # 🔥 Retrieve more, filter later
        D, I = index.search(query_vec, k=4)

        contexts = [documents[i] for i in I[0]]

        # 🔥 FILE-AWARE FILTERING
        query_lower = query.lower()

        if "server" in query_lower:
            contexts = [c for c in contexts if "server.js" in c] or contexts
        elif "api" in query_lower:
            contexts = [c for c in contexts if "api.py" in c] or contexts
        elif "rag" in query_lower:
            contexts = [c for c in contexts if "rag.py" in c] or contexts

        context = "\n\n".join(contexts)

        # 🔥 Limit size
        context = context[:1800]

        # 🧠 Improved prompt
        prompt = f"""
You are a coding assistant.

Rules:
- Focus on the relevant file mentioned in the question
- Do NOT mix multiple files unless necessary
- Explain clearly and completely
- Do NOT hallucinate
- If answer not found, say: "Not found in code"

Code Context:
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
            timeout=240
        )

        result = response.json().get("response", "").strip()

        if not result:
            return "⚠️ No response"

        return result

    except Exception as e:
        return f"❌ Error: {str(e)}"


# 🚀 Run
if __name__ == "__main__":

    load_codebase()
    index = create_index()

    while True:
        q = input("\nAsk: ")
        print(ask_question(index, q))