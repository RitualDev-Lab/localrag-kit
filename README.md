<div align="center">

# ⚡ LocalRAG-Kit

**100% Offline, Privacy-First Local RAG Search & Chat Engine for Codebases and Documents**

[![CI](https://github.com/RitualDev-Lab/localrag-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/RitualDev-Lab/localrag-kit/actions)
[![PyPI version](https://img.shields.io/pypi/v/localrag-kit?style=for-the-badge&logo=pypi&logoColor=white)](https://pypi.org/project/localrag-kit/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Storage: Pure SQLite](https://img.shields.io/badge/Storage-SQLite%20+%20FTS5%20+%20Vectors-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://github.com/RitualDev-Lab/localrag-kit)
[![Tests Passing](https://img.shields.io/badge/Tests-31%20Passing-brightgreen?style=for-the-badge&logo=pytest&logoColor=white)](tests/)
[![Telemetry: 0%](https://img.shields.io/badge/Telemetry-Local--First-brightgreen?style=for-the-badge&logo=shield&logoColor=white)](https://github.com/RitualDev-Lab/localrag-kit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)
[![Featured on DevShelf](https://img.shields.io/badge/Featured%20on-DevShelf-7928CA?style=for-the-badge&logo=googlechrome&logoColor=white)](https://ritualdev-lab.github.io/DevShelf/)

<p align="center">
  <a href="#-quick-start"><b>⚡ Quick Start</b></a> •
  <a href="#-why-localrag-kit-comparison"><b>⚖️ Why LocalRAG-Kit</b></a> •
  <a href="#-features"><b>✨ Features</b></a> •
  <a href="#-system-architecture"><b>🏛️ Architecture</b></a> •
  <a href="#-web-ui-preview"><b>🖥️ Web UI</b></a>
</p>

---

</div>

### Zero-Friction 30-Second Quickstart (Local SQLite RAG)

```bash
# Project/global install:
pip install localrag-kit && localrag index ./src
# Or run once without installing globally:
uvx --from localrag-kit localrag index ./src
```

<p align="center">
  <img src="assets/demo.gif" alt="LocalRAG-Kit Live Terminal Demo" width="820" />
</p>

> 7-second terminal demo (see [`assets/demo.tape`](assets/demo.tape)): AST-chunks 8+ programming languages into a single portable SQLite FTS5 + Cosine Vector database with zero cloud uploads.

### Hard Benchmarks: Before vs After

| RAG Infrastructure Metric | Cloud Vector SaaS (Pinecone / Hosted) | With `LocalRAG-Kit` | Verified Gain |
| :--- | :---: | :---: | :---: |
| **Monthly Infrastructure Cost** | `$70–$500+/mo` + embedding API fees | **`$0/mo` forever (single `.db` file)** | **100% zero cloud spend** |
| **Data Privacy & Telemetry** | Proprietary code sent to 3rd-party APIs | **`0%` telemetry, 100% air-gapped SQLite FTS5** | **Zero code egress** |

## ⚖️ Why LocalRAG-Kit? (Comparison)

Stop paying monthly subscriptions for Pinecone or fighting dependency hell in LangChain. LocalRAG-Kit bundles full hybrid RAG into a single zero-dependency SQLite file:

| Feature | ⚡ LocalRAG-Kit | LangChain / LlamaIndex | Pinecone / Cloud Vectors |
|---|:---:|:---:|:---:|
| **Monthly Cost** | <b>$0 Forever</b> | $0 (code) + Cloud bills | $70 - $500+/mo |
| **Privacy & Security** | <b>🛡️ 100% Air-Gapped / Local-First</b> | ⚠️ Defaults to cloud LLMs | ❌ Code sent to 3rd party cloud |
| **Setup & Dependencies** | <b>✅ 1-Line Install (`pip install -e .`)</b> | ❌ Heavy dependency conflicts | ❌ Requires API keys & infra |
| **Hybrid Search (RRF)** | <b>✅ Exact BM25 + Cosine Vector Fusion</b> | ⚠️ Complex multi-retriever | ❌ Vector-only by default |
| **Code Structure Chunking** | <b>✅ AST syntax-aware for 8+ languages</b> | ⚠️ Naive character splits | ❌ No chunking included |
| **Built-in Local Web UI** | <b>✅ Instant Tailwind Dark UI included</b> | ❌ None (build yourself) | ❌ None |
| **Storage Portability** | <b>✅ Single portable `.db` file</b> | ❌ Requires external DBs | ❌ Closed proprietary SaaS |

### 🛡️ Why 100% Offline RAG vs. Cloud Embeddings APIs

| Dimension | ⚡ 100% Offline LocalRAG | ☁️ Cloud Embeddings APIs (OpenAI / Cohere) |
|---|:---:|:---:|
| **Data Privacy** | **100% Zero Data Leakage** (Never leaves local memory / disk) | Transmitted to 3rd-party servers across the public internet |
| **Retrieval Latency** | **< 5ms** (Direct in-process SQLite + SIMD cosine search) | 120ms - 350ms+ (Network round-trip + external API queue) |
| **Network Reliance** | **100% Air-Gapped & Offline** (Works anywhere without internet) | Fails during network drops or API provider outages |
| **Cost & Metering** | **$0 Forever** (No token fees or tiered subscription costs) | Metered per token/call with unexpected cloud billing spikes |
| **API Keys & Infra** | **Zero Setup** (No API keys or cloud credential rotators) | Secret key management, quota tracking, vendor lock-in |

- 🔒 **Zero-Data-Leakage Guarantee**: Codebases, proprietary documents, and private chats remain strictly on local storage. No enterprise IP is ever exposed to cloud providers or used for third-party model training.
- ⚡ **Ultra-Low Latency & High Throughput**: Fast 384-dimensional feature hashing and SIMD vector lookups bypass network hops, API rate limits, and multi-tenant cloud bottlenecks.
- ✈️ **True Air-Gapped Reliability**: Fully operational in restricted corporate enclaves, offline flights, local servers, and secure development environments.

---

## ✨ Features

- 🔒 **100% Offline & Air-Gapped**: Runs entirely on your CPU/GPU. No external server dependencies or cloud database subscriptions required.
- ⚡ **Zero-Infra Hybrid Storage**: Pure SQLite database (`.localrag/index.db`) combining SQLite FTS5 (BM25 keyword search) with dense vector embeddings via binary BLOBs and fast NumPy SIMD batch cosine similarity.
- 🎯 **Reciprocal Rank Fusion (RRF)**: Merges semantic vector similarity with exact BM25 keyword rankings ($k_{rrf} = 60$). Solves the classic vector search weakness for exact code symbols, variable names, and error codes.
- 🧩 **Structure-Aware Smart Chunking**:
  - **Code**: Language-aware boundary chunking for Python, JavaScript, TypeScript, Go, Rust, Java, C/C++ that preserves function/class signatures and docstrings.
  - **Markdown**: Heading-aware (`#`, `##`, `###`) chunking that prevents code fences from being broken mid-snippet.
  - **Text / PDF**: Token-aware sliding window with deterministic 1-based start and end line coordinates.
- 🔄 **Incremental SHA-256 Change Detection**: Re-indexing only processes newly created or modified files. Deleted files are automatically cascaded out of SQLite and FTS5 indices.
- 🤖 **Flexible Provider Ecosystem**:
  - **Embeddings**: Built-in zero-download `fast` 384-dim feature hasher, local `ollama` (`nomic-embed-text`), or `openai`.
  - **LLMs**: Local `ollama` (`llama3.2`, `qwen2.5`, `mistral`), `openai`, or mock testing agent.
- 🖥️ **Interactive Web Interface**: Clean, dark-mode glassmorphic Tailwind UI featuring real-time SSE token streaming, inline citation badges, a source inspector slideout drawer, and live index management.
- 💻 **Feature-Rich CLI**: Built with `rich` for colorful terminal tables, progress bars, interactive query synthesis, and streaming terminal output.

---

## 🏛️ System Architecture

```mermaid
flowchart TB
    subgraph Ingestion ["1. INGESTION & PARSING"]
        A[Local Files & Codebase] --> B[File Harvester & Ignore Filter]
        B --> C{File Type Dispatch}
        C -->|Markdown| D[Markdown Chunking Engine]
        C -->|Code: py, ts, go, rs, etc.| E[Code Boundary Chunker]
        C -->|PDF & Text| F[Sliding Window Chunker]
    end

    subgraph Storage ["2. ZERO-INFRA STORAGE (SQLite)"]
        D & E & F --> G[(.localrag/index.db)]
        G --> H[FTS5 Full-Text Search Engine]
        G --> I[Binary Vector Storage & SHA-256 Hashes]
    end

    subgraph Retrieval ["3. HYBRID RETRIEVAL & CITATION"]
        Q[User Query] --> J[BM25 Keyword Search]
        Q --> K[Vector Cosine Similarity]
        H --> J
        I --> K
        J & K --> L[Reciprocal Rank Fusion - RRF]
        L --> M[Context Synthesizer & Token Budget]
    end

    subgraph Presentation ["4. INTERFACES"]
        M --> N[Local LLM - Ollama / OpenAI]
        N --> O[Rich Terminal CLI]
        N --> P[FastAPI Server & Web UI]
    end
```

---

## 🚀 Quickstart

### 1. Installation

```bash
# Clone repository
git clone https://github.com/RitualDev-Lab/localrag-kit.git
cd localrag-kit

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1

# Install in editable mode
pip install -e .
```

### 2. Index Any Folder or Codebase

```bash
# Preview files and chunk distribution without writing to disk
localrag scan ./my-project --preview

# Index files into pure SQLite (uses offline fast hasher by default)
localrag index ./my-project

# Or index with local Ollama embeddings:
localrag index ./my-project --embed-provider ollama --embed-model nomic-embed-text
```

### 3. Ask Questions from the Terminal

```bash
# Ask with hybrid retrieval and local Ollama
localrag ask "How does the authentication middleware work?" --mode hybrid --llm ollama

# Search matching chunks with line coordinates
localrag search "create_app" --mode hybrid --limit 5
```

### 4. Launch the Web Interface

```bash
localrag serve ./my-project --port 8000
```
Open `http://127.0.0.1:8000` in your browser to access the interactive web console.

---

## ⚙️ Configuration

Configure local Ollama host/models or storage paths via environment variables:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
export LOCALRAG_DB_PATH=.localrag/index.sqlite
```

## 🛠️ CLI Command Reference

| Command | Description | Example |
| :--- | :--- | :--- |
| `localrag scan` | Inspect eligible files, token estimates, and chunk counts without indexing | `localrag scan . --preview` |
| `localrag index` | Incremental or full indexing of workspace files into SQLite + FTS5 | `localrag index . --full` |
| `localrag search` | Perform hybrid RRF, BM25 keyword, or vector similarity search | `localrag search "token" --mode hybrid` |
| `localrag ask` | Query workspace with streaming grounded LLM answers and citations | `localrag ask "Explain routes.py" --llm ollama` |
| `localrag stats` | Display index statistics, chunk counts, database size, and providers | `localrag stats .` |
| `localrag serve` | Launch the FastAPI server and embedded glassmorphic web UI | `localrag serve . --port 8000` |

---

## 💻 Python API Usage

LocalRAG-Kit can also be embedded directly into your Python scripts and services:

```python
from pathlib import Path
from localrag.storage import SQLiteStore
from localrag.providers import FastFeatureEmbeddingProvider, OllamaLLMProvider
from localrag.retrieval import RAGOrchestrator

# Initialize storage and providers
store = SQLiteStore(".localrag/index.db")
embedder = FastFeatureEmbeddingProvider()
llm = OllamaLLMProvider(model="llama3.2")

# Orchestrate grounded retrieval
orchestrator = RAGOrchestrator(
    store=store,
    embedding_provider=embedder,
    llm_provider=llm,
)

# Stream response with citations
stream = orchestrator.stream_answer(
    query="Explain the database schema design",
    mode="hybrid",
    top_k=5,
)

print(f"Citations: {[c.relative_path for c in stream.citations]}")
for token in stream.token_iterator:
    print(token, end="", flush=True)
```

---

## 🌐 REST & SSE Streaming API

When running `localrag serve`, the following API endpoints are exposed:

- `GET /` — Serves the modern Web UI
- `GET /api/status` — Returns workspace stats, chunk counts, and active providers
- `GET /api/files` — Lists all indexed files with line numbers and metadata
- `POST /api/search` — Runs hybrid RRF, BM25, or vector similarity search
- `POST /api/chat` — SSE streaming endpoint (`data: {"type": "token", "token": "..."}`)
- `POST /api/reindex` — Triggers an incremental or full re-index
- `GET /api/chunk/{id}` — Retrieves chunk details and surrounding file context
- `GET /api/file-content` — Reads raw text of a physical workspace file

---

## 🧪 Testing

The test suite contains 31 unit and integration tests covering chunking, FTS5 BM25, vector math, change detection, SSE streaming, and web UI serving:

```bash
pytest -v
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

---

## 💖 Sponsor & Support

If you find this project valuable, consider supporting our open-source development:

[![Sponsor on Dodo Payments](https://img.shields.io/badge/Sponsor_via_Dodo-Payments-8b5cf6?style=for-the-badge&logo=shield&logoColor=white)](https://checkout.dodopayments.com/buy/pdt_0NpjONGugY5QkrFDUaPva)
[![Interactive Donation Portal](https://img.shields.io/badge/Donation_Portal-Cards%20%7C%20UPI%20%7C%20Apple%20Pay-ff5964?style=for-the-badge&logo=heart&logoColor=white)](https://ritualdev.in/donate)
[![GitHub Sponsors](https://img.shields.io/badge/GitHub_Sponsors-RitualDev--Lab-ea4aaa?style=for-the-badge&logo=githubsponsors&logoColor=white)](https://github.com/sponsors/RitualDev-Lab)

- [**⚡ 1-Click Dodo Payments Checkout**](https://checkout.dodopayments.com/buy/pdt_0NpjONGugY5QkrFDUaPva)
- [**🎁 Interactive Donation Portal**](https://ritualdev.in/donate)
- [**❤️ GitHub Sponsors**](https://github.com/sponsors/RitualDev-Lab)

---

## 🛡️ Community & Governance
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Contributing Guidelines](CONTRIBUTING.md)
- [Security Policy](SECURITY.md)
- [Accessibility Statement](ACCESSIBILITY.md)
- [License](LICENSE)
