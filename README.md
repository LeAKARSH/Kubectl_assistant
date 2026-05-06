# Kubectl Assistant

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue.svg" alt="Python Version">
  <img src="https://img.shields.io/badge/Node.js-18+-green.svg" alt="Node Version">
  <img src="https://img.shields.io/badge/License-MIT-orange.svg" alt="License">
</p>

An AI-powered Kubernetes command generator that converts natural language queries into accurate kubectl commands using RAG (Retrieval Augmented Generation) + LLM with Chain-of-Thought reasoning.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [Document Ingestion](#document-ingestion)
- [Fine-Tuning](#fine-tuning)
- [Troubleshooting](#troubleshooting)
- [API Reference](#api-reference)
- [Security](#security)
- [License](#license)
- [Credits](#credits)

## Overview

Kubectl Assistant is an intelligent assistant that helps users generate Kubernetes commands through natural language. It combines:

- **Rule-based generation** for deterministic, fast responses
- **LLM-powered generation** with Chain-of-Thought (CoT) reasoning for complex queries
- **RAG retrieval** from Kubernetes documentation datasets
- **Document Q&A** for uploading and querying custom Kubernetes documentation

## Features

- Natural language to kubectl command conversion
- RAG-based retrieval from Kubernetes documentation
- Hybrid approach combining rule-based and LLM generation
- Chain-of-Thought reasoning for better accuracy
- Document upload & Q&A (PDF, DOCX, images via OCR)
- User feedback collection for continuous improvement
- LoRA fine-tuning with DPO (Direct Preference Optimization)
- Interactive CLI with Rich UI
- Modern Web UI built with React + Vite
- Debug mode for understanding command generation

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend (React)                        │
│                     http://localhost:5173                   │
└────────────────────────────┬────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Backend                          │
│                      Port: 8000                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ Router   │  │ Intent   │  │ Retrieval│  │ Ingestion│    │
│  │          │  │ Classifier│  │          │  │          │    │
│  └─────┬─────┘  └──────────┘  └────┬─────┘  └──────────┘    │
│        │                            │                        │
│        ▼                            ▼                        │
│  ┌─────────────────────────────┐                           │
│  │      main.py (Core Logic)    │                           │
│  │  - Command generation        │                           │
│  │  - Slot extraction           │                           │
│  │  - Rule-based fallback       │                           │
│  │  - LLM generation            │                           │
│  └──────────────┬───────────────┘                           │
│                 │                                            │
│        ┌────────┴────────┐                                    │
│        ▼                ▼                                    │
│  ┌───────────┐    ┌──────────────┐                           │
│  │ ChromaDB  │    │   LLM Model  │                           │
│  │ (RAG)     │    │ (Qwen 1.5B)  │                           │
│  └───────────┘    └──────────────┘                           │
└─────────────────────────────────────────────────────────────┘
```

## Project Structure

```
kubectl-assistant/
├── main.py                  # Core CLI and command generation logic
├── api.py                   # FastAPI REST endpoints for web UI
├── router.py                # Intent classification and routing
├── retrieval.py             # Hybrid retrieval from ChromaDB
├── ingestion.py             # Document processing pipeline (PDF/DOCX/OCR)
├── intent_classifier.py    # Query intent detection (kubectl/document/hybrid)
├── document_model.py        # Lazy-load document Q&A model (Qwen 3.5-2B)
├── config.py               # Configuration settings
├── train_adapter.py         # LoRA fine-tuning with DPO
├── requirements.txt        # Python dependencies
├── run-all.ps1             # One-click startup script (Windows)
├── run-all.sh              # One-click startup script (Linux/Mac)
├── user_feedback.jsonl     # Collected user feedback for training
├── k8s_rag_db/             # ChromaDB vector store for kubectl docs
├── merged_coder_1.5b/      # Downloaded base model (Qwen2.5-Coder-1.5B-Instruct)
├── _uploaded/              # User-uploaded documents
└── ui/                    # React frontend
    ├── src/
    │   ├── App.jsx         # Main React application
    │   ├── api.js          # API client functions
    │   ├── main.jsx        # React entry point
    │   ├── index.css       # Global styles
    │   └── components/     # React components
    │       ├── Header.jsx
    │       ├── Sidebar.jsx
    │       ├── CommandOutput.jsx
    │       └── DebugPanel.jsx
    ├── package.json
    ├── vite.config.js
    └── dist/               # Built frontend assets
```

## Prerequisites

### Software Requirements

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.10+ | Required for backend |
| Node.js | 18+ | Required for frontend |
| npm | Comes with Node.js | Package manager |
| Git | 2.0+ | For cloning (optional) |

### Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16 GB |
| Storage | 10 GB | 20 GB |
| GPU | Optional | 6+ GB VRAM |

**Note**: The application runs on CPU by default. GPU accelerates LLM inference but is not required.

### Platform Support

- **Windows**: PowerShell with `run-all.ps1`
- **Linux**: Bash with `run-all.sh` (or manual startup)
- **macOS**: Bash with `run-all.sh` (or manual startup)

## Installation

### 1. Clone or Navigate to the Project

```bash
# If cloning from git
git clone https://github.com/your-repo/kubectl-assistant.git
cd kubectl-assistant

# Or if already downloaded
cd /path/to/kubectl-assistant
```

### 2. Create Python Virtual Environment

```bash
# Linux/Mac
python3 -m venv venv

# Windows
python -m venv venv
```

### 3. Activate Virtual Environment

```bash
# Linux/Mac
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate

# Windows (CMD)
venv\Scripts\activate.bat
```

### 4. Install Python Dependencies

```bash
pip install -r requirements.txt
```

The following packages will be installed:
- `rich` - Rich CLI formatting
- `torch` - PyTorch for LLM inference
- `transformers` - Hugging Face transformers
- `peft` - Parameter-efficient fine-tuning
- `trl` - Transformer Reinforcement Learning
- `datasets` - Hugging Face datasets
- `chromadb` - Vector database
- `sentence-transformers` - Embedding models
- `bitsandbytes` - 8-bit quantization
- `accelerate` - Distributed training
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `python-multipart` - File uploads
- `tiktoken` - Tokenization
- `pdfplumber` - PDF text extraction
- `python-docx` - Word document parsing
- `easyocr` - OCR for images

### 5. Install Frontend Dependencies

```bash
cd ui
npm install
cd ..
```

### 6. Configure Environment Variables (Optional)

While not strictly required, you can create a `.env` file for custom configuration:

```bash
# Linux/Mac
cat > .env << 'EOF'
HF_TOKEN=your_huggingface_token_here
BASE_MODEL_PATH=merged_coder_1.5b
CHROMA_DB_PATH=k8s_rag_db
EOF

# Windows
echo HF_TOKEN=your_huggingface_token_here > .env
echo BASE_MODEL_PATH=merged_coder_1.5b >> .env
echo CHROMA_DB_PATH=k8s_rag_db >> .env
```

**Getting a HuggingFace Token** (if needed):
1. Go to [HuggingFace Settings](https://huggingface.co/settings/tokens)
2. Create a new token with "Read" permissions
3. Copy the token to the `.env` file

### 7. Download the Base Model

On first run, the application will automatically download the base model (`Qwen/Qwen2.5-Coder-1.5B-Instruct`) from HuggingFace. This is approximately 3GB.

The model files will be stored in `merged_coder_1.5b/` directory.

## Running the Application

### Method 1: Automated

#### Windows (PowerShell)

```powershell
.\run-all.ps1
```

#### Linux/Mac

```bash
chmod +x run-all.sh
./run-all.sh
```

This script will:
1. Start the FastAPI backend on `http://127.0.0.1:8000`
2. Start the Vite dev server on `http://127.0.0.1:5173`

### Method 2: Manual Startup

If you prefer to run components separately:

#### Start the Backend

```bash
# Activate venv first
# Linux/Mac
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate

# Run FastAPI server
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

#### Start the Frontend

```bash
cd ui
npm run dev
```

### Access the Application

| Component | URL |
|-----------|-----|
| Web UI | http://localhost:5173 |
| API Docs | http://localhost:8000/docs |
| API Status | http://localhost:8000/status |

## Usage Guide

### Web UI

1. Open http://localhost:5173 in your browser
2. Type a natural language query in the input box
3. Press Enter or click the send button

#### Example Queries

| Natural Language | Generated kubectl Command |
|------------------|---------------------------|
| "List all pods in dev namespace" | `kubectl get pods -n dev` |
| "Get logs from pod api-server and follow" | `kubectl logs api-server -f` |
| "Expose deployment my-app on port 80 as ClusterIP" | `kubectl expose deployment my-app --port=80 --type=ClusterIP` |
| "Create deployment frontend using image nginx with 3 replicas" | `kubectl create deployment frontend --image=nginx --replicas=3` |
| "Update the image of deployment web to nginx:1.26" | `kubectl set image deployment/web nginx=nginx:1.26` |
| "Scale deployment web to 5 replicas in prod" | `kubectl scale deployment web --replicas=5 -n prod` |
| "Restart deployment backend in staging" | `kubectl rollout restart deployment/backend -n staging` |
| "Delete pod nginx in default namespace" | `kubectl delete pod nginx -n default` |
| "Describe deployment api in prod" | `kubectl describe deployment api -n prod` |
| "Create configmap app-config with mode=production" | `kubectl create configmap app-config --from-literal=mode=production` |

### Sidebar Controls

The sidebar provides several controls:

- **RAG Retrieval Toggle**: Enable/disable RAG context retrieval
- **Debug Mode**: Show reasoning and extracted slots
- **Rebuild RAG Index**: Force rebuild the ChromaDB index
- **Train LoRA (DPO)**: Start fine-tuning with user feedback
- **Document Ingest**: Upload PDF/DOCX/images for Q&A
- **Quick Prompts**: Pre-defined example queries

### CLI Mode

You can also run the application in CLI mode:

```bash
python main.py
```

Available commands:
- `/help` - Show help message
- `/examples` - Show example queries
- `/rag on` - Enable RAG context retrieval
- `/rag off` - Disable RAG context retrieval
- `/rag rebuild` - Force rebuild the RAG database
- `/train` - Trigger LoRA training
- `/clear` - Clear screen
- `/exit` - Quit

## Configuration

### Configuration File (config.py)

The `config.py` file contains all configuration options:

```python
import os

# Base model settings
BASE_MODEL_PATH = os.getenv("BASE_MODEL_PATH", "Qwen/Qwen2.5-Coder-1.5B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "")

# ChromaDB settings
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "k8s_rag_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "kubectl_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")

# RAG retrieval settings
USE_RERANKER = os.getenv("USE_RERANKER", "true").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "4"))
DENSE_WEIGHT = float(os.getenv("DENSE_WEIGHT", "0.65"))
LEXICAL_WEIGHT = float(os.getenv("LEXICAL_WEIGHT", "0.35"))

# Document model settings
DOC_MODEL_PATH = os.getenv("DOC_MODEL_PATH", "Qwen/Qwen3.5-2B")
USE_8BIT_DOC = os.getenv("USE_8BIT_DOC", "true").lower() == "true"
PROJECT_DOCS_COLLECTION = os.getenv("PROJECT_DOCS_COLLECTION", "project_docs")
```

### Environment Variables

You can override defaults via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_TOKEN` | (none) | HuggingFace access token |
| `BASE_MODEL_PATH` | `merged_coder_1.5b` | Path to base model |
| `ADAPTER_PATH` | (empty) | Path to LoRA adapter |
| `CHROMA_DB_PATH` | `k8s_rag_db` | ChromaDB database path |
| `COLLECTION_NAME` | `kubectl_docs` | ChromaDB collection name |
| `EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `USE_RERANKER` | `true` | Enable cross-encoder reranking |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Reranker model |
| `FINAL_TOP_K` | `4` | Final number of chunks to retrieve |
| `DENSE_WEIGHT` | `0.65` | Weight for dense embeddings |
| `LEXICAL_WEIGHT` | `0.35` | Weight for lexical matching |
| `DOC_MODEL_PATH` | `Qwen/Qwen3.5-2B` | Document Q&A model |
| `USE_8BIT_DOC` | `true` | Use 8-bit quantization for doc model |

### Model Configuration

The project uses two models:

1. **Base Model**: `Qwen/Qwen2.5-Coder-1.5B-Instruct`
   - Primary model for kubectl command generation
   - ~3GB download size

2. **Document Model**: `Qwen/Qwen3.5-2B`
   - Used for document Q&A
   - 8-bit quantized by default if GPU available

## Document Ingestion

### Supported File Types

- **PDF** (.pdf) - Text and tables extracted
- **Word** (.docx, .doc) - Text and tables extracted
- **Images** (.png, .jpg, .jpeg, .bmp, .tiff) - OCR via EasyOCR

### How to Upload

1. Click the upload zone in the sidebar
2. Select a file (PDF, DOCX, or image)
3. Click "Ingest File" button
4. Wait for processing to complete
5. Ask questions about the document

### Processing Pipeline

1. **Text Extraction**: PDF/DOCX parsed, images OCR'd
2. **Chunking**: Text split into ~512 token chunks
3. **Summarization**: Each chunk summarized using document model
4. **Embedding**: Chunks embedded and stored in ChromaDB

### Document Q&A Usage

After uploading a document:
1. Ask questions like "Summarize the document" or "What does it say about X?"
2. The system will use the uploaded document as context
3. Answers are generated using the document model

## Fine-Tuning (Advanced)

### Collecting Feedback

When you receive a command:
1. Review the generated command
2. Click **👍 Yes** if correct
3. Click **👎 No** and provide the correct command

Feedback is saved to `user_feedback.jsonl` for training.

Example feedback entry:
```json
{"prompt": "Create a pod named busybox-test that runs the command sleep 1000.", "chosen": "kubectl run busybox-test --image=busybox --restart=Never -- sleep 1000", "rejected": ""}
```

### Training the Model

1. Ensure you have at least 5+ feedback entries with corrections
2. Click "Train LoRA (DPO)" in the sidebar
3. Wait for training to complete (may take several minutes)
4. Restart the backend to use the new adapter

Training uses Direct Preference Optimization (DPO) to improve the model based on your corrections.

### Training Configuration

The `train_adapter.py` script uses:
- **Base Model**: Qwen/Qwen2.5-Coder-1.5B-Instruct
- **LoRA Config**: r=16, lora_alpha=32, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
- **DPO Config**: beta=0.1, learning_rate=5e-5, 3 epochs

## Troubleshooting

### Issue: Model not loading

**Symptoms**: Status shows "Model Unavailable"

**Solutions**:
1. Ensure internet connection for first download
2. Verify sufficient disk space (3GB+)
3. Check that `merged_coder_1.5b/` directory is accessible
4. Try running the API directly: `python -c "from transformers import AutoTokenizer; tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-Coder-1.5B-Instruct')"`

### Issue: RAG not available

**Symptoms**: Status shows "RAG Off" with "NOT AVAILABLE"

**Solutions**:
1. Run `/rag rebuild` in CLI
2. Or click "Rebuild RAG Index" in web UI
3. Check that `k8s_rag_db/` directory exists and has data

### Issue: Slow performance

**Solutions**:
1. Close unnecessary applications to free RAM
2. Reduce `INITIAL_RETRIEVE_K` in config (default: 24)
3. Use a GPU if available
4. Disable reranker by setting `USE_RERANKER=false` in config
5. Reduce `FINAL_TOP_K` to 2 or 3

### Issue: Port already in use

**Error**: `Port 8000 already in use`

**Solutions**:

```bash
# Linux/Mac - Find and kill process
lsof -i :8000
kill -9 <PID>

# Windows - Find and kill process
netstat -ano | findstr :8000
taskkill /PID <PID> /F
```

### Issue: Out of memory

**Solutions**:
1. Set `USE_8BIT_DOC=true` in config
2. Reduce batch sizes in code
3. Close other applications
4. If on CPU, consider reducing ChromaDB batch sizes

### Issue: Import errors

**Solutions**:

```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt

# Verify venv activation
# Linux/Mac
source venv/bin/activate
python -c "import torch; print(torch.__version__)"

# Windows
venv\Scripts\Activate
python -c "import torch; print(torch.__version__)"
```

### Issue: Document ingestion fails

**Solutions**:
1. Check file format is supported (PDF, DOCX, PNG, JPG)
2. Ensure file is not password protected
3. For large PDFs, processing may take several minutes

### Issue: Training fails

**Solutions**:
1. Ensure at least 5 feedback entries exist in `user_feedback.jsonl`
2. Feedback entries need both "chosen" and "rejected" fields for DPO
3. Check GPU availability or reduce batch size

## API Reference

The FastAPI backend exposes the following endpoints:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/status` | GET | Get model and RAG status |
| `/generate` | POST | Generate kubectl command |
| `/rag/toggle` | POST | Enable/disable RAG |
| `/rag/rebuild` | POST | Rebuild RAG index |
| `/ingest` | POST | Upload document for Q&A |
| `/ingest/status` | GET | Check ingestion status |
| `/feedback` | POST | Submit user feedback |
| `/train` | POST | Trigger LoRA training |

### Generate Request Example

```json
POST /generate
{
  "query": "List all pods in dev namespace",
  "debug": true
}
```

### Generate Response Example

```json
{
  "message": "",
  "command": "kubectl get pods -n dev",
  "reasoning": "Rule-based: high confidence (0.85)",
  "clarify": "",
  "path": "Rule",
  "response_kind": "command",
  "elapsed": 0.15,
  "slots": {
    "action": "get",
    "resource": "pod",
    "namespace": "dev"
  }
}
```

## Project Components

### main.py
The core module containing:
- `generate()` - Main command generation function
- `extract_slots()` - Parse natural language into structured slots
- `build_rule_based_plan()` - Rule-based command generation
- `hybrid_retrieve()` - RAG retrieval with dense + lexical fusion
- `decode_model_output()` - LLM inference with CoT

### router.py
Routes requests based on intent:
- `kubectl` - Pure kubectl command generation
- `document` - Document Q&A
- `hybrid` - Both kubectl and document context
- `clarify` - Need more information

### intent_classifier.py
Classifies user intent using keyword matching:
- kubectl action keywords
- document query keywords

### retrieval.py
Hybrid retrieval combining:
- Dense (embedding) similarity
- Lexical (BM25-style) overlap
- Optional cross-encoder reranking

### ingestion.py
Document processing:
- PDF text extraction (pdfplumber)
- DOCX parsing (python-docx)
- Image OCR (easyocr)
- Chunking with tiktoken
- Summarization with document model

## RAG Database Details

### Data Sources

The RAG system retrieves from:
1. **HuggingFace Datasets**:
   - ComponentSoft/k8s-kubectl-cot-20k
   - ComponentSoft/k8s-kubectl-35k
   - ComponentSoft/k8s-kubectl
   - sozercan/k8s-instructions

2. **User Feedback File**: `user_feedback.jsonl`

3. **Uploaded Documents**: `project_docs` collection

### Retrieval Process

1. Query embedding using `all-MiniLM-L6-v2`
2. Initial retrieval: 24 chunks (configurable via `INITIAL_RETRIEVE_K`)
3. Lexical scoring overlap
4. Fusion with weights: 65% dense, 35% lexical
5. Optional reranking with cross-encoder
6. Final top-K: 4 chunks (configurable)

## Security

- Commands generated are suggestions - always verify before running
- The application does not connect to actual Kubernetes clusters
- Model files and database are stored locally
- Keep your HuggingFace token secure and never commit it to version control

## License

This project is provided as-is for educational and development purposes. See the LICENSE file for details.

## Credits

- **Base Model**: [Qwen/Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct)
- **Document Model**: [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- **RAG Datasets**: [ComponentSoft/k8s-kubectl-cot-20k](https://huggingface.co/datasets/ComponentSoft/k8s-kubectl-cot-20k), [ComponentSoft/k8s-kubectl-35k](https://huggingface.co/datasets/ComponentSoft/k8s-kubectl-35k), [sozercan/k8s-instructions](https://huggingface.co/datasets/sozercan/k8s-instructions)
- **Embedding Model**: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- **Reranker**: [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2)

## Quick Reference

```bash
# Activate environment
# Linux/Mac
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate

# Start everything (platform-specific)
# Linux/Mac
./run-all.sh

# Windows
.\run-all.ps1

# Manual start
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload

# CLI mode
python main.py
```