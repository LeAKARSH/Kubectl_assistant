"""
CPU‑friendly file ingestion: PDF, Word, images → text → chunks → Chroma.
"""
import os
import threading
from pathlib import Path
from typing import List, Dict, Optional, Any
import re
import tiktoken
import traceback

# UI feedback will be written to this global status (polled by Gradio / CLI)
ingestion_status = {"message": "", "complete": False, "chunks": 0}

def _update_status(msg: str, complete: bool = False, chunks: int = 0):
    ingestion_status["message"] = msg
    ingestion_status["complete"] = complete
    ingestion_status["chunks"] = chunks

def token_count(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))

def chunk_text(text: str, max_tokens: int = 512, overlap: int = 50) -> List[Dict[str, Any]]:
    """
    Chunk text into segments of ~max_tokens tokens, with some overlap.
    Returns list of dicts with 'text' and 'type' = 'text'.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)
        chunks.append({"text": chunk_text, "type": "text"})
        start = end - overlap if end - overlap > start else end
    return chunks

def extract_text_from_pdf(file_path: str) -> str:
    import pdfplumber
    text = []
    with pdfplumber.open(file_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text.append(page_text)
            # Extract tables as markdown
            tables = page.extract_tables()
            for table in tables:
                if table:
                    # Convert table to simple markdown
                    md = "\n".join([" | ".join([cell or "" for cell in row]) for row in table])
                    text.append(f"\n[TABLE]\n{md}\n[/TABLE]\n")
    return "\n".join(text)

def extract_text_from_docx(file_path: str) -> str:
    import docx
    document = docx.Document(file_path)
    text = []
    for para in document.paragraphs:
        text.append(para.text)
    for table in document.tables:
        rows = [[cell.text for cell in row.cells] for row in table.rows]
        md = "\n".join([" | ".join(row) for row in rows])
        text.append(f"\n[TABLE]\n{md}\n[/TABLE]\n")
    return "\n".join(text)

def extract_text_from_image(file_path: str) -> str:
    """Extract text via OCR (easyocr on CPU)."""
    import easyocr
    reader = easyocr.Reader(['en'], gpu=False)
    result = reader.readtext(file_path, detail=0)
    return " ".join(result)

def ingest_file(file_path: str):
    """
    Main entry point. Runs in a background thread.
    Extracts text, chunks, embeds, stores in project_docs Chroma collection.
    """
    _update_status(f"📄 Processing {Path(file_path).name}...")
    try:
        ext = Path(file_path).suffix.lower()
        if ext == '.pdf':
            raw_text = extract_text_from_pdf(file_path)
        elif ext in ('.docx', '.doc'):
            raw_text = extract_text_from_docx(file_path)
        elif ext in ('.png', '.jpg', '.jpeg', '.bmp', '.tiff'):
            raw_text = extract_text_from_image(file_path)
        else:
            _update_status(f"❌ Unsupported file type: {ext}", complete=True)
            return

        if not raw_text.strip():
            _update_status("⚠️ No text found in file.", complete=True)
            return

        # Chunking
        chunks = chunk_text(raw_text)

        # --- Summarization/Distillation Step ---
        from document_model import generate_doc_answer
        summaries = []
        for i, chunk in enumerate(chunks):
            _update_status(f"🧠 Summarizing chunk {i+1}/{len(chunks)}...")
            prompt = (
                "You are an expert summarizer. Provide a detailed summary of the following text. "
                "Include all key facts, technical details, and important concepts.\n\n"
                f"Text:\n{chunk['text']}\n\nSummary:"
            )
            try:
                summary = generate_doc_answer(prompt, max_tokens=300)
                summaries.append(f"--- Section {i+1} ---\n{summary}")
            except Exception as e:
                print(f"Summarization error on chunk {i}: {e}")
        
        final_summary = "\n\n".join(summaries)
        summary_path = Path("current_doc_summary.txt")
        summary_path.write_text(final_summary, encoding="utf-8")
        # ---------------------------------------
        _update_status(f"⚙️ Chunked into {len(chunks)} pieces. Embedding...")

        # Get project_docs Chroma collection
        import chromadb
        from chromadb.utils import embedding_functions
        from config import CHROMA_DB_PATH, PROJECT_DOCS_COLLECTION, EMBED_MODEL

        client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
        # Create or get collection
        try:
            collection = client.get_collection(PROJECT_DOCS_COLLECTION, embedding_function=embed_fn)
        except Exception:
            collection = client.create_collection(
                name=PROJECT_DOCS_COLLECTION,
                embedding_function=embed_fn,
                metadata={"hnsw:space": "cosine"}
            )

        # Store chunks with metadata
        docs = [ch["text"] for ch in chunks]
        ids = [f"{Path(file_path).stem}_{i}" for i in range(len(chunks))]
        metas = [{
            "source": Path(file_path).name,
            "chunk_id": i,
            "type": "text",
            "doc_id": Path(file_path).stem
        } for i in range(len(chunks))]

        batch_size = 8
        for i in range(0, len(docs), batch_size):
            collection.add(
                documents=docs[i:i+batch_size],
                ids=ids[i:i+batch_size],
                metadatas=metas[i:i+batch_size]
            )

        _update_status(f"✅ Indexed {len(chunks)} chunks from {Path(file_path).name}", complete=True, chunks=len(chunks))
    except Exception as e:
        err = "".join(traceback.format_exception_only(type(e), e)).strip()
        _update_status(f"Error: {err}", complete=True)

def start_ingestion_thread(file_path: str):
    """Launch ingestion in background thread."""
    thread = threading.Thread(target=ingest_file, args=(file_path,), daemon=True)
    thread.start()
