import os

# Existing config from rag_cli_4.py – reproduced here so other modules can use them
BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "C:\\Local Disk D\\Internship\\INTERNSHIP\\MODELS_TRAINED\\latest_2")
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "k8s_rag_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "kubectl_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "4"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.65"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.35"))

# New document model config
DOC_MODEL_PATH = os.getenv("DOC_MODEL_PATH", "Qwen/Qwen3.5-2B")   # Replace with your 2B model
USE_8BIT_DOC = os.getenv("USE_8BIT_DOC", "true").lower() == "true"

# New collection for uploaded documents
PROJECT_DOCS_COLLECTION = os.getenv("PROJECT_DOCS_COLLECTION", "project_docs")
