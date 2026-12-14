# Support Intelligence

A local banking-support service combining **77-class intent classification**, document
retrieval, and operator-reviewed RAG drafts. It includes a web workspace, a FastAPI API,
and a CUDA-enabled Mistral provider running in Docker Compose.

**Scope:** English, independent requests; 10 unverified demonstration articles.
Automatic sending, authenticated account access, and real banking operations are not implemented.

## Features

- **MiniLM + CatBoost and DistilBERT**, using an 80/20 probability blend.
- Document search using **dense retrieval, BM25, or reciprocal rank fusion**.
- **Mistral Nemo Instruct 12B, Q3_K_M GGUF**, served by **llama.cpp / CUDA**.
- Question-only triage separated from evidence selection: forced banking predictions
  are not treated as proof that an unrelated request is in scope.
- Constrained evidence-ID selection and server-side assembly of exact quotations.
  Provenance is checked; semantic relevance still needs human review.
- Typed responses, request IDs, stage timings, Prometheus-format metrics, bounded
  HTTP metric labels, and failure/recovery checks.

## Architecture

```mermaid
flowchart LR
    UI[Operator workspace] --> API[FastAPI]
    API --> C[MiniLM + CatBoost / DistilBERT]
    API --> R[Dense document retrieval]
    API --> T[Mistral: question-only triage]
    T -->|knowledge| E[Mistral: select evidence IDs]
    R -->|articles and fragment catalog| E
    T -->|other routes| V[Validation and API response]
    E --> V
    C -->|separate intent prediction| V
```

The diagram shows data dependencies. In the current code, classification and retrieval
run sequentially before LLM triage. The classifier does not filter retrieved articles.
`/v1/answer` always invokes the LLM; a confidence-gated bypass is **not** implemented.

## Quick start on the prepared workstation

1. Start Docker Desktop with Linux containers and NVIDIA GPU support.
2. Open the project in VS Code and select the existing `study` environment.
3. Run **`run_22_ui_start.py`**. It prepares the existing artifacts, rebuilds the API
   image, starts both containers, waits for container health, and opens the workspace.
4. Open [the workspace](http://127.0.0.1:8000/) or [Swagger](http://127.0.0.1:8000/docs).
5. Stop both containers with **`run_08_docker_stop.py`**.

LM Studio is not needed for this Docker profile. The shared `.vscode/launch.json`
contains workstation-specific interpreter paths; update those on another machine.

Equivalent entry points from the repository root:

```powershell
python run_22_ui_start.py
python run_24_service_acceptance.py
python run_08_docker_stop.py
```

### Prerequisites and artifacts

A fresh clone is **not a self-contained download-and-train bootstrap**. Model weights,
embeddings, local manifests, and caches are intentionally excluded from Git.

| Asset | Expected location |
|---|---|
| Trained CatBoost classifier | `models/catboost_minilm_final.cbm` |
| Fine-tuned DistilBERT and tokenizer | `models/distilbert_banking77_final/` |
| BANKING77 label metadata | `data/dataset_infos.json` |
| Cached MiniLM encoder | Existing Hugging Face cache, checked by script 09 |
| Existing Mistral GGUF | `model_file` in `docker_llm_config.json` |
| Document index | `.artifacts/knowledge_base/`, built by script 12 |

Use **19 → 20 → 21** for GPU preparation, full-stack startup, and GPU/RAG verification.
Script 22 wraps script 20 and opens the UI. If the knowledge index is missing or
articles change, run **12 → 22 → 24** with cached MiniLM and its dependencies.

The tested workstation uses an **RTX 3060 Ti 8 GB**. The LLM profile requests 28 GPU
layers, a 4,096-token context, and one slot. Remaining layers use CPU/RAM: this is
partial GPU offload, not a fully GPU-resident model. Other GPU processes affect fit.

The existing GGUF is bind-mounted **read-only**, not downloaded again or copied into
the image. Runtime images and Python dependencies may be downloaded during preparation.
The llama.cpp image is resolved and retained by digest in a local manifest.

## API

| Endpoint | Purpose | LLM |
|---|---|---|
| `POST /v1/classify` | Intent, uncalibrated confidence, top-five classes, review flag | No |
| `POST /v1/retrieve` | Document candidates: `dense`, `bm25`, or `hybrid` | No |
| `POST /v1/answer` | Classification, retrieval, triage, evidence selection, validation | Yes |
| `GET /v1/knowledge` | Article count, covered intents, KB version | No |
| `GET /health/live` | HTTP process liveness | No |
| `GET /health/ready` | Component availability, not answer quality | Provider probe |
| `GET /metrics` | Process-local metrics in Prometheus text format | No |

Example for `/v1/answer`:

```json
{"text":"The cash machine kept my card"}
```

Example for `/v1/retrieve`:

```json
{"text":"The cash machine kept my card","method":"dense","top_k":5}
```

`/v1/answer` calls the components internally; callers do not need to invoke the
other endpoints first.

### Response outcomes

| Status | Meaning |
|---|---|
| `draft` | An extractive draft with selected source quotations |
| `clarify` | The request does not identify a sufficiently specific issue |
| `out_of_scope` | An explicitly unrelated, non-banking request |
| `unsupported` | A banking knowledge question not answered by available articles |
| `escalate` | Private account data, an actual banking operation, or staff intervention is needed |

`escalate` is a recommendation, not an actual CRM handoff. Responses retain
`requires_human_review=true` and `auto_response_allowed=false`.

Classifier `confidence`, retrieval `score`, and response correctness are different
quantities. A `fallback=true` flag does not invoke RAG when calling `/v1/classify`.
A high intent confidence does not establish answerability.

## Operator workspace

Choose RAG drafting, classification, or retrieval. Enter an English request, submit
with Enter or the button, and inspect the decision, sources, quotations, timings,
and JSON. Shift+Enter inserts a newline.

The visible conversation is an in-memory journal of independent requests, **not
multi-turn context**. Reloading or clearing it does not delete server or Docker logs.

## Verification

| Entry point | Scope |
|---|---|
| `run_23_ui_verify.py` | Real Docker delivery of UI assets and one RAG request; not browser automation |
| `run_24_service_acceptance.py` | 15 authored cases, timings, confusion matrix, KB coverage, metrics, review CSV |
| `run_21_llm_docker_verify.py` | GPU offload, GGUF hash, read-only mount, RAG, ML/retrieval regression, recovery |
| `run_core_checks.py` | Portable CPU/HTTP contracts without model weights or datasets |

For CPU-only contracts, use Python 3.12 with service dependencies:

```powershell
python -m pip install -r requirements-service.lock.txt
python run_core_checks.py
```

This installation is for a separate development/CI environment. Ordinary use on the
prepared workstation does not require reinstalling `study`. `requirements.txt`
contains research/training compatibility ranges, not a tested lock. Docker installs
CPU PyTorch separately and uses `requirements-inference.txt`.

### Saved evidence

These are saved results, not fresh measurements from this documentation update.

- [Classifier report](reports/final_test_results.csv): ensemble accuracy **92.53%**,
  macro-F1 **92.50%** on the saved BANKING77 test evaluation. These measure intent
  assignment, not RAG correctness.
- [Development acceptance](reports/acceptance/20261211T161524Z/report.json):
  **15/15 authored cases**, zero technical errors, sequential p50 **1.532 s**,
  p95 **12.063 s**. The examples were used during tuning: this is not independent
  accuracy, production OOD recall, a load test, or an SLA.
- [Release validation](reports/checks/release_validation.json): 39 Linux contract
  tests; the local suite had 59 executed tests and 16 HTTP tests skipped in `study`
  and covered separately in Linux.
- [Provider recovery](reports/checks/provider_recovery.json): unavailable LLM returns
  an error without a fabricated draft, classification remains available, readiness recovers.

Semantic review remains pending in the [review sheet](reports/acceptance/20261211T161524Z/human_review.csv).
The GitHub Actions workflow is configured; a hosted CI run has not been verified.
The latest visual browser recheck was not performed because localhost browser access
was declined. Historical browser checks do not prove the latest UI rendering.

## Repository layout

```text
service/                 FastAPI, model adapter, retrieval, RAG, schemas, metrics
service/static/          Offline HTML/CSS/JavaScript workspace
src/                     Training and historical ML/LLM/retrieval experiments
knowledge/               Demonstration articles and authored regression cases
models/                  Local trained artifacts (ignored)
.artifacts/              Local manifests and document index (ignored)
reports/                 Selected evidence and generated evaluation reports
compose*.yaml            Bootstrap, ML, retrieval and provider profiles
run_*.py                 VS Code-friendly launch and verification scripts
docs/                    Architecture, operations, evaluation and interview guide
.github/workflows/       CPU contract CI configuration
```

## Operational boundaries

Only the API is published, at `127.0.0.1:8000`; the LLM port stays inside Docker.
One RAG pipeline is admitted at a time. Busy requests return 429, upstream
format/evidence failures return 502, unavailability returns 503, and LLM timeouts
return 504. Unexpected internal errors return a safe 500 response.

Metrics labels are bounded and omit request text and request IDs. Structured API
events omit text, but diagnostic llama.cpp logs may contain context. Docker log
rotation is configured as three 10 MB files per service.

Public Internet deployment, authentication, rate limiting, independent semantic
validation, approved bank policies, and conversational context require further work.

## Documentation

- [Detailed technical interview guide — Russian](docs/technical_interview_guide_ru.md)
- [Architecture and API contract](docs/architecture.md)
- [Operations](docs/operations.md)
- [Evaluation and known limitations](docs/quality.md)
- [Portfolio wording and roadmap](docs/portfolio.md)
- [Historical implementation workflow](docs/implementation_history.md)

Before publishing, review data/model licenses and report contents. `.gitignore`
excludes heavy artifacts and local configuration; it does not redact retained
reports, delete files, or untrack files already committed to Git.
