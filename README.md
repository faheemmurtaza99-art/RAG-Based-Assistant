# Python Basics RAG Assistant

A Retrieval-Augmented Generation (RAG) app built with Gradio, ChromaDB,
Sentence Transformers, and the Gemini API. It answers from uploaded documents
only and displays retrieved chunks with their source locations.

## Included sample documents
- `sample_docs/python_basics.pdf`
- `sample_docs/python_basics.docx`
- `sample_docs/python_basics.txt`
- `sample_docs/python_basics.csv`

Topic: beginner Python programming.

## Run locally
1. Install Python 3.10 or newer.
2. Create and activate a virtual environment.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Set your Gemini key as an environment variable (never hard-code it):

   **Windows PowerShell**
   ```powershell
   $env:GEMINI_API_KEY="YOUR_KEY"
   python app.py
   ```

   **macOS/Linux**
   ```bash
   export GEMINI_API_KEY="YOUR_KEY"
   python app.py
   ```

5. Open the local Gradio URL printed in the terminal.

The first run downloads the `all-MiniLM-L6-v2` embedding model. ChromaDB data
is persisted in `chroma_data/`.

## Deploy to Hugging Face Spaces (free)
1. Create a new Space at https://huggingface.co/new-space.
2. Choose **Gradio** as the SDK and a Python runtime.
3. Upload `app.py`, `requirements.txt`, `README.md`, `banned_words.txt`, and
   the four files in `sample_docs/`.
4. Open Space **Settings → Variables and secrets → New secret**.
5. Add a secret named `GEMINI_API_KEY` with your Gemini API key.
6. Restart/rebuild the Space. Do not put the key in source code or commit it.

The app stores ChromaDB in the Space filesystem. Free Spaces may lose local
persistent data when rebuilt or restarted; re-ingest the sample files if needed.

## Pipeline
Four loaders (PDF/DOCX/TXT-or-MD/CSV) → 800-character chunks with 120-character
overlap → `all-MiniLM-L6-v2` embeddings → persistent ChromaDB → top-4 retrieval
with a distance threshold → context-only Gemini prompt → banned-word checks →
Gradio interface.

## Notes
- Each chunk keeps its source filename and page/row/paragraph location.
- PDF page and CSV row numbers are recorded directly. DOCX has no dependable
  page layout in its file structure, so the loader records paragraph number and
  counts explicit page breaks when present.
- A SHA-256 file hash prevents ingesting the exact same file twice.
- Edit `banned_words.txt` to add/remove restricted terms. The starter file
  contains example placeholders; replace them with the terms required by your
  instructor.
- Never upload private or confidential documents.
