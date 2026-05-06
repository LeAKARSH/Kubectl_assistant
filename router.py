"""
Agentic router: classifies intent, retrieves, generates response.
"""
from typing import Dict
from intent_classifier import classify_intent
from retrieval import retrieve_for_intent
from kubectl_pipeline import generate_kubectl, get_kubectl_rag_collection
from document_model import generate_doc_answer
from ingestion import ingestion_status
import chromadb
from chromadb.utils import embedding_functions
from config import CHROMA_DB_PATH, PROJECT_DOCS_COLLECTION, EMBED_MODEL, USE_RERANKER, RERANKER_MODEL

# Global reranker (loaded once)
_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None and USE_RERANKER:
        from sentence_transformers import CrossEncoder
        try:
            _reranker = CrossEncoder(RERANKER_MODEL)
        except Exception:
            _reranker = False  # mark as failed
    return _reranker if _reranker is not False else None

def _get_project_docs_collection():
    """Get or create the project_docs Chroma collection."""
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    try:
        return client.get_collection(PROJECT_DOCS_COLLECTION, embedding_function=embed_fn)
    except Exception:
        return None

def _build_doc_qa_prompt(query: str, chunks: list) -> str:
    context = "\n\n".join([f"[Doc {i}] {ch['doc']}" for i, ch in enumerate(chunks, 1)])
    return (
        "You are a helpful assistant that answers questions based on the provided document excerpts.\n"
        "If the answer is not in the excerpts, say 'I cannot find that information in the document.'\n\n"
        f"### Document excerpts:\n{context}\n\n"
        f"### Question: {query}\n"
        "### Answer:"
    )

def route_and_generate(user_input: str) -> Dict[str, str]:
    """
    Main entry point from UI/CLI.
    Returns: {"command": "", "reasoning": "", "clarify": ""}
    """
    intent = classify_intent(user_input)

    # For kubectl only: delegate entirely to the existing pipeline
    if intent == "kubectl":
        return generate_kubectl(user_input)

    # For clarify: ask for more details
    if intent == "clarify":
        return {"command": "", "reasoning": "", "clarify": "Could you clarify what you'd like to do? Try adding more specific terms like 'get pods' or 'summarize the document'."}

    # For document and hybrid: need retrieval and possibly the doc model
    kubectl_col = get_kubectl_rag_collection()
    project_col = _get_project_docs_collection()
    reranker = _get_reranker()

    chunks = retrieve_for_intent(user_input, intent, kubectl_col, project_col, reranker)

    if intent == "document":
        import os
        from pathlib import Path
        summary_file = Path("current_doc_summary.txt")
        if not summary_file.exists():
            return {"command": "", "reasoning": "", "clarify": "No documents have been uploaded yet. Please upload a PDF/Word file first."}
        
        doc_summary = summary_file.read_text(encoding="utf-8")
        prompt = (
            "You are a helpful assistant that answers questions based on the provided document summary.\n"
            "If the answer is not in the summary, say 'I cannot find that information in the document.'\n\n"
            f"### Document Summary:\n{doc_summary}\n\n"
            f"### Question: {user_input}\n"
            "### Answer:"
        )
        try:
            answer = generate_doc_answer(prompt)
        except Exception as e:
            return {"command": "", "reasoning": "", "clarify": f"Document model error: {str(e)}"}
        # Format: we return the answer as 'command' (for simplicity) and empty reasoning.
        return {"command": answer, "reasoning": "", "clarify": ""}

    if intent == "hybrid":
        # Use document chunks to inform a kubectl command generation.
        # We'll create a custom prompt for the kubectl pipeline that includes doc context.
        if not chunks:
            # Fallback to kubectl only
            return generate_kubectl(user_input)

        # Extract relevant info from document chunks to prepend to the user's request.
        doc_context = "\n".join([ch["doc"][:200] for ch in chunks[:2]])  # limited length
        enhanced_input = f"Using the following document context:\n{doc_context}\n\nUser request: {user_input}"
        return generate_kubectl(enhanced_input)

    # Fallback
    return generate_kubectl(user_input)