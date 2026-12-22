---
title: Agentic RAG Assistant
emoji: 📄
colorFrom: purple
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Ask questions about your documents with AI agents
---

# Agentic RAG Assistant

Upload your documents (PDF, TXT, CSV, Excel) and ask questions about them in plain English.
A team of AI agents searches the documents, computes exact figures from tables, writes an
answer that cites its sources, and checks it before showing it.

**Live demo:** https://huggingface.co/spaces/saoussen1985/agentic-rag-assistant

## Features

- **Several formats:** PDF (text pages), plain text, CSV and Excel (every sheet).
- **Answers with sources:** every fact points to the passage it comes from (file, page,
  sheet or row), and the passages can be opened under the answer.
- **AI agents:** a planner decides how to answer, a retriever finds the passages, a table
  tool computes exact statistics with pandas, a writer drafts the answer and a validator
  checks it (and searches again when nothing was found).
- **Guardrails:** upload limits, prompt-injection detection, refusal of harmful requests,
  a caring reply to messages about self-harm, masking of emails, phone and card numbers,
  and friendly error messages.
- **Private by design:** the models run inside the app (no external AI API), and each
  session keeps its documents in memory only, separate from other users.

## How it works

```mermaid
flowchart TB
    user(["User"])

    subgraph ui["Streamlit interface"]
        uploader["Document upload"]
        chat["Chat"]
    end

    subgraph ingestion["1. Ingestion"]
        upload_checks{{"Upload checks<br/>count, size, table rows"}}
        loaders["Loaders<br/>PDF, TXT, CSV, Excel"]
        chunker["Chunker"]
        tables[("Tables<br/>pandas")]
    end

    subgraph store["2. Session vector store"]
        embeddings["Embeddings<br/>all-MiniLM-L6-v2"]
        chroma[("Chroma<br/>in memory, one per session")]
    end

    subgraph input_guard["3. Question guardrails"]
        question_checks{{"Clean, length,<br/>prompt injection"}}
        safety{{"Self-harm, dangerous requests,<br/>toxicity: toxic-bert"}}
        mask_in{{"Mask emails, phones, cards"}}
    end

    subgraph agents["4. Agent workflow: LangGraph"]
        planner["Planner"]
        direct["Direct reply"]
        retriever["Retriever"]
        table_tool["Table tool"]
        writer["Writer<br/>Qwen2.5-1.5B on CPU"]
        validator["Validator"]
    end

    subgraph output_guard["5. Answer guardrails"]
        answer_check{{"Toxicity check"}}
        mask_out{{"Mask personal data<br/>in answer and passages"}}
    end

    user --> uploader
    user --> chat
    uploader --> upload_checks --> loaders --> chunker --> embeddings --> chroma
    loaders --> tables

    chat --> question_checks --> safety --> mask_in --> planner
    planner -- "greeting or question about the app" --> direct
    planner -- "question about the documents" --> retriever
    chroma -. "closest passages" .-> retriever
    retriever -- "calculation needed" --> table_tool
    tables -. "exact statistics" .-> table_tool
    retriever --> writer
    table_tool --> writer
    writer --> validator
    validator -- "nothing found: search again with more passages" --> retriever
    validator --> answer_check
    direct --> answer_check
    answer_check --> mask_out --> answer(["Answer with sources<br/>and agent steps"])
    answer --> user
```

The architecture and the role of each agent are described in
[docs/architecture.md](docs/architecture.md).

## Tech stack

| Part | Choice |
|------|--------|
| User interface | Streamlit |
| Agents | LangGraph |
| RAG building blocks | LangChain |
| Vector store | Chroma (in memory) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Language model | `Qwen/Qwen2.5-1.5B-Instruct`, run locally on CPU with transformers |
| Moderation | `unitary/toxic-bert` |
| Tables | pandas |
| Deployment | Docker on Hugging Face Spaces |

## Getting started

Requirements: Python 3.13 and about 5 GB of free disk space for the models.

```bash
git clone https://github.com/saoussen-slii/agentic-rag-assistant.git
cd agentic-rag-assistant

python -m venv .venv
# Windows: .venv\Scripts\activate    macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env    # optional: every setting has a default value
streamlit run app.py
```

The app opens at http://localhost:8501. The models are downloaded on first use; to download
them in advance, run `python scripts/download_models.py`.

### With Docker

```bash
docker build -t agentic-rag-assistant .
docker run -p 7860:7860 agentic-rag-assistant
```

Then open http://localhost:7860. The models are part of the image, so the app starts
without downloading anything.

## Configuration

Every setting is optional and is read from environment variables or from the `.env` file
(see [.env.example](.env.example)).

| Variable | Default | Purpose |
|----------|---------|---------|
| `LLM_MODEL` | `Qwen/Qwen2.5-1.5B-Instruct` | Language model that writes the answers |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Model used for semantic search |
| `MODERATION_MODEL` | `unitary/toxic-bert` | Classifier for hate, threats and offensive language |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters shared by two consecutive chunks |
| `TOP_K` | `4` | Passages retrieved per question |
| `MAX_FILES` | `10` | Files accepted at the same time |
| `MAX_FILE_SIZE_MB` | `10` | Maximum size of one file |
| `MAX_TABLE_ROWS` | `5000` | Maximum rows per table (CSV file or Excel sheet) |
| `MAX_QUESTION_CHARS` | `1000` | Maximum length of a question |
| `LOG_LEVEL` | `INFO` | Detail of the logs: `DEBUG`, `INFO`, `WARNING` or `ERROR` |
| `HF_TOKEN` | none | Hugging Face token: optional, only gives faster model downloads |

The Streamlit server and theme are set in [.streamlit/config.toml](.streamlit/config.toml).

## Development

```bash
pip install -r requirements-dev.txt
pytest          # tests (no model download needed)
ruff check .    # linter
ruff format .   # formatter
```

## Project structure

```
app.py                  Streamlit interface
agentic_rag/
  config.py             settings, read from the environment
  logging_config.py     log format and level
  ingestion/            file loaders and chunking
  store/                embeddings and vector store
  rag/                  language model, prompt and grounded answers
  agents/               planner, table tool, validator and the LangGraph workflow
  guardrails/           upload and question checks, safety, data masking, errors
scripts/                model download script (used by the Docker build)
tests/                  unit and workflow tests
docs/                   architecture, deployment, limitations
Dockerfile              image used by Hugging Face Spaces
.github/workflows/      deployment to the Space on every push to main
```

## Deployment

Every push to `main` copies the repository to the Hugging Face Space, which builds the
Docker image and restarts the app. See [docs/deployment.md](docs/deployment.md).

## Limitations

The app works best with English documents, runs a small language model on CPU (answers
take several seconds), and cannot read scanned PDFs. The full list is in
[docs/limitations.md](docs/limitations.md).
