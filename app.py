import os
import re
import csv
import hashlib
from pathlib import Path

import gradio as gr
import chromadb
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
from docx import Document
from google import genai

DATA_DIR = Path("chroma_data")
COLLECTION_NAME = "python_basics_knowledge"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4
MAX_DISTANCE = 0.85

SYSTEM_PROMPT = """You are a Retrieval-Augmented Generation assistant for beginner Python.
Answer using ONLY the supplied retrieved context. Do not use outside knowledge.
Keep the answer short and clear. Cite the source filename and page/row/paragraph
provided in the context, for example [python_basics.pdf, page 2].
If the context does not contain the answer, say: "I don't know — I couldn't find
that in the documents." Never invent facts or citations."""

# Load the model and persistent vector database once when the Space starts.
embedder = SentenceTransformer(EMBED_MODEL_NAME)
client = chromadb.PersistentClient(path=str(DATA_DIR))
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

def load_pdf(path):
    reader = PdfReader(path)
    records = []
    for page_no, page in enumerate(reader.pages, start=1):
        content = page.extract_text() or ""
        if content.strip():
            records.append((content, {"source": Path(path).name, "location": f"page {page_no}"}))
    return records

def load_docx(path):
    doc = Document(path)
    records = []
    page_no = 1
    for para_no, paragraph in enumerate(doc.paragraphs, start=1):
        text = paragraph.text.strip()
        if text:
            records.append((text, {
                "source": Path(path).name,
                "location": f"page {page_no}, paragraph {para_no}"
            }))
        # Word documents may not store reliable page boundaries. Explicit page
        # breaks are counted; otherwise paragraphs are assigned to page 1.
        if 'w:type="page"' in paragraph._p.xml or "w:lastRenderedPageBreak" in paragraph._p.xml:
            page_no += 1
    return records

def load_text(path):
    content = Path(path).read_text(encoding="utf-8", errors="ignore")
    return [(content, {"source": Path(path).name, "location": "page 1"})] if content.strip() else []

def load_csv(path):
    records = []
    with open(path, newline="", encoding="utf-8-sig") as file:
        for row_no, row in enumerate(csv.DictReader(file), start=2):
            text = " | ".join(f"{key}: {value}" for key, value in row.items() if value not in (None, ""))
            if text.strip():
                records.append((text, {"source": Path(path).name, "location": f"row {row_no}"}))
    return records

def load_file(path):
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".docx":
        return load_docx(path)
    if suffix in (".txt", ".md"):
        return load_text(path)
    if suffix == ".csv":
        return load_csv(path)
    raise ValueError(f"Unsupported file type: {suffix}")

def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def ingest_files(files):
    if not files:
        return "Please upload at least one supported file.", knowledge_table()
    added_files, skipped_files, added_chunks = [], [], 0
    for uploaded in files:
        path = uploaded if isinstance(uploaded, str) else uploaded.name
        digest = file_hash(path)
        existing = collection.get(where={"file_hash": digest}, include=["metadatas"])
        if existing["ids"]:
            skipped_files.append(Path(path).name)
            continue
        records = load_file(path)
        ids, docs, metas = [], [], []
        for record_no, (content, metadata) in enumerate(records):
            for chunk_no, chunk in enumerate(split_text(content)):
                chunk_id = f"{digest}_{record_no}_{chunk_no}"
                ids.append(chunk_id)
                docs.append(chunk)
                metas.append({
                    **metadata,
                    "file_hash": digest,
                    "chunk_no": chunk_no + 1
                })
        if ids:
            vectors = embedder.encode(docs, normalize_embeddings=True).tolist()
            collection.add(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
            added_chunks += len(ids)
            added_files.append(Path(path).name)
        else:
            skipped_files.append(f"{Path(path).name} (no readable text)")
    status = f"Added {len(added_files)} file(s) and {added_chunks} chunk(s)."
    if skipped_files:
        status += " Skipped: " + ", ".join(skipped_files) + " (already ingested or empty)."
    return status, knowledge_table()

def knowledge_table():
    result = collection.get(include=["metadatas"])
    grouped = {}
    for meta in result.get("metadatas", []):
        name = meta.get("source", "Unknown")
        grouped.setdefault(name, set()).add(meta.get("file_hash", ""))
    rows = [[name, len(hashes)] for name, hashes in sorted(grouped.items())]
    return rows

def read_banned_words():
    path = Path("banned_words.txt")
    if not path.exists():
        return []
    return [line.strip().lower() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]

def contains_banned(text, banned):
    lowered = text.lower()
    return [word for word in banned if re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", lowered)]

def answer_question(message, history):
    banned = read_banned_words()
    if contains_banned(message, banned):
        return "Sorry, I can't help with that request because it contains a restricted term.", "Question blocked by the banned-words filter."
    if collection.count() == 0:
        return "I don't know — please ingest your documents first.", "The knowledge base is empty."
    query_vector = embedder.encode([message], normalize_embeddings=True).tolist()
    result = collection.query(
        query_embeddings=query_vector,
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"]
    )
    docs = result["documents"][0]
    metas = result["metadatas"][0]
    distances = result["distances"][0]
    selected = [(doc, meta, dist) for doc, meta, dist in zip(docs, metas, distances)
                if dist <= MAX_DISTANCE]
    if not selected:
        return "I don't know — I couldn't find that in the documents.", "No sufficiently similar chunks were found."
    context_parts = []
    panel_parts = []
    for doc, meta, dist in selected:
        citation = f'{meta.get("source", "unknown")}, {meta.get("location", "location unknown")}'
        context_parts.append(f"[SOURCE: {citation}]\n{doc}")
        panel_parts.append(f"Source: {citation} | Similarity distance: {dist:.3f}\n{doc}")
    context = "\n\n".join(context_parts)
    retrieved_panel = "\n\n---\n\n".join(panel_parts)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return ("The documents were retrieved, but the LLM is not configured. "
                "Add GEMINI_API_KEY in your Hugging Face Space Secrets."), retrieved_panel
    try:
        model_client = genai.Client(api_key=api_key)
        response = model_client.models.generate_content(
            model="gemini-2.0-flash",
            contents=f"{SYSTEM_PROMPT}\n\nRETRIEVED CONTEXT:\n{context}\n\nUSER QUESTION:\n{message}"
        )
        answer = (response.text or "").strip()
    except Exception as error:
        return f"LLM error: {error}", retrieved_panel

    if contains_banned(answer, banned):
        answer = "Sorry, I can't provide that response because it contains a restricted term."
    return answer, retrieved_panel

def handle_chat(message, history):
    if not message or not message.strip():
        return history or [], "", "Enter a question to retrieve document chunks."
    answer, chunks = answer_question(message, history or [])
    updated = list(history or [])
    updated.append({"role": "user", "content": message})
    updated.append({"role": "assistant", "content": answer})
    return updated, "", chunks

with gr.Blocks(title="Python Basics RAG Assistant") as demo:
    gr.Markdown("# Python Basics — Document RAG Assistant\nUpload your own course documents, ingest them, then ask questions grounded only in those files.")
    with gr.Row():
        uploads = gr.File(
            label="Upload PDF, DOCX, TXT/MD, or CSV files",
            file_count="multiple",
            file_types=[".pdf", ".docx", ".txt", ".md", ".csv"],
            type="filepath"
        )
        ingest_btn = gr.Button("Ingest files", variant="primary")
    ingest_status = gr.Markdown()
    gr.Markdown("### Knowledge base")
    knowledge = gr.Dataframe(headers=["Source file", "Unique file versions"], datatype=["str", "number"], interactive=False)
    refresh_btn = gr.Button("Refresh knowledge-base table")
    gr.Markdown("### Ask the assistant")
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(type="messages", height=430, label="Chat")
            with gr.Row():
                question = gr.Textbox(
                    label="Your question",
                    placeholder="Ask a question about the uploaded Python documents...",
                    scale=5,
                    lines=2
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
        with gr.Column(scale=2):
            retrieved = gr.Textbox(
                label="Retrieved chunks (with source locations)",
                lines=24,
                interactive=False
            )
    send_btn.click(handle_chat, inputs=[question, chatbot], outputs=[chatbot, question, retrieved])
    question.submit(handle_chat, inputs=[question, chatbot], outputs=[chatbot, question, retrieved])
    ingest_btn.click(ingest_files, inputs=uploads, outputs=[ingest_status, knowledge])
    refresh_btn.click(knowledge_table, outputs=knowledge)
    demo.load(knowledge_table, outputs=knowledge)

if __name__ == "__main__":
    demo.launch()
