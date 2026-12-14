# Support Intelligence

A local banking-support service combining **77-class intent classification**, document
retrieval, and operator-reviewed RAG drafts. It includes a web workspace, a FastAPI API,
and a CUDA-enabled Mistral provider running in Docker Compose.

| BANKING77 accuracy | Macro-F1 | Demo knowledge base | Latest authored regression |
|---:|---:|---:|---:|
| 92.53% | 92.50% | 77 articles | 17/17 cases |

Classifier metrics and authored regression results measure different things; neither establishes RAG correctness. See [Verification](#verification).

![RAG-assisted operator workspace](images/rag-answer.png)

*Duplicate-payment request: intent prediction, extractive draft, and mandatory operator review.*

**Scope:** English, independent requests; 77 unverified demonstration articles,
one for each classifier intent. Coverage of an intent does not guarantee that every
question about it is answerable; live rates, tariffs and account data are absent.
Automatic sending, authenticated account access, and real banking operations are not implemented.

## Features

- **MiniLM + CatBoost and DistilBERT**, using an 80/20 probability blend.
- Document search using **dense retrieval, BM25, or reciprocal rank fusion**.
- **Mistral Nemo Instruct 12B, Q3_K_M GGUF**, served by **llama.cpp / CUDA**.
- Question-only triage separated from evidence selection: forced banking predictions
  are not treated as proof that an unrelated request is in scope.
- After knowledge triage, predictions with confidence at least 0.60 restrict evidence
  to the predicted intent; a missing matching retrieved article produces `unsupported`.
- Constrained evidence-ID selection and server-side assembly of exact quotations.
  Provenance is checked; semantic relevance still needs human review.
- Bilingual operator workspace (EN/RU), with a persistent language preference.
- Typed responses, request IDs, stage timings, Prometheus-format metrics, bounded
  HTTP metric labels, and failure/recovery checks.

## Architecture

```mermaid
flowchart LR
    UI[Operator workspace] --> API[FastAPI]
    API --> C[MiniLM + CatBoost / DistilBERT]
    API --> R[Dense document retrieval]
    API --> T[Mistral: question-only triage]
    T -->|knowledge| G[Intent evidence gate]
    C --> G
    R --> G
    G -->|eligible articles| E[Mistral: select evidence IDs]
    G -->|no matching instruction| V
    T -->|other routes| V[Validation and API response]
    E --> V
    C -->|separate intent prediction| V
```

The diagram shows data dependencies. In the current code, classification and retrieval
run sequentially before LLM triage. For knowledge requests with classifier confidence
at least 0.60, only retrieved articles matching the predicted intent reach evidence
selection. With no match, the server abstains; below 0.60, all retrieved candidates
remain eligible. The scores are uncalibrated. A confident classification error or a
retrieval miss can therefore suppress a valid answer. This gate does not verify
semantic relevance within an intent. `/v1/answer` always invokes question-only LLM
triage; successful classification alone does not bypass the LLM or produce an answer.

## Operator workspace

The workspace supports three independent modes: RAG drafting, intent classification,
and document retrieval. The interface defaults to English and can switch to Russian;
only the language preference is saved in `localStorage`. Requests, model output,
source quotations and raw JSON remain untranslated. The pipeline expects English input.

### Intent classification

![Standalone intent classification](images/classification.png)

*Predicted banking intent, uncalibrated confidence and alternative classes, without retrieval or LLM generation.*

### Hybrid retrieval

![Hybrid RRF document retrieval](images/hybrid-retrieval.png)

*Dense and BM25 rankings combined with RRF. The operator can inspect ranked documents, scores and full articles independently of classification and generation.*

### Evidence inspection

![RAG source inspection](images/evidence-sources.png)

*The extractive draft is linked to its source document, version and exact quotation. Provenance checks do not establish semantic relevance or policy correctness.*

### Decision transparency

The analysis panel exposes routing decisions, review requirements, top-five classifier
candidates, per-stage latency, request IDs, component versions and raw JSON.

Example trace for `Why was I charged twice for the same card payment?`:

| Decision | Value |
|---|---|
| Outcome | Extractive draft · review required |
| Predicted intent | `transaction_charged_twice` |
| Uncalibrated confidence | 98.2% |
| Automatic sending | Disabled |
| Classification / retrieval | 0.05 s / 0.01 s |
| Generation / evidence validation | 5.70 s / 0.00 s (display precision) |
| Total | 5.75 s |

<details>
<summary>Example classifier candidates and trace metadata</summary>

| Candidate | Score |
|---|---:|
| `transaction_charged_twice` | 98.2% |
| `card_payment_fee_charged` | 0.5% |
| `extra_charge_on_statement` | 0.3% |
| `direct_debit_payment_not_recognised` | 0.2% |
| `card_payment_not_recognised` | 0.2% |

| Component | Identifier |
|---|---|
| Request | `59c1fd1b-c56a-4bd1-8889-24514d49b769` |
| Model | `support-mistral` |
| Ensemble | `banking77-ensemble-7863656d8271ef43` |
| Knowledge base | `demo-kb-8d5eec2a57ecb2d9` |
| Prompt | `rag-routing-v8` |

</details>

This trace is from a separate demonstration run; screenshot timings may differ.
It is not a latency benchmark. Confidence does not establish answer correctness.

### Request routing examples

| Customer request | Observed outcome |
|---|---|
| Why was I charged twice for the same card payment? | Extractive draft · review required |
| I'm hungry | Out of scope |
| What is the current balance of my account? | Bank staff required; no automatic handoff |

Submit with Enter or the action button; Shift+Enter inserts a newline. The visible
conversation is an in-memory journal of independent requests, **not multi-turn context**.
Reloading or clearing it does not delete server or Docker logs.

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

### Knowledge base maintenance

The editable knowledge source is `knowledge/articles.json`. Existing intent names,
including `Refund_not_showing_up` and `reverted_card_payment?`, match the classifier
labels exactly. After editing articles, run `run_12_kb_build.py`, then restart the
stack with `run_22_ui_start.py` and run `run_24_service_acceptance.py`. The index
has already been rebuilt for the 77-article version. Article metadata remains
`demo_unverified`; none of these texts is an approved policy of a real bank.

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

<details>
<summary>Interactive OpenAPI documentation (Swagger UI)</summary>

![FastAPI Swagger UI](images/swagger.png)

</details>

Example for `/v1/answer`:

```json
{"text":"Why was I charged twice for the same card payment?"}
```

Example for `/v1/retrieve`:

```json
{"text":"How do I activate my new debit card?","method":"hybrid","top_k":5}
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

## Verification

| Entry point | Scope |
|---|---|
| `run_23_ui_verify.py` | Real Docker delivery of UI assets and one RAG request; not browser automation |
| `run_24_service_acceptance.py` | Authored cases, timings, confusion matrix, KB coverage, metrics, review CSV |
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

Results have different dates and scopes; intent metrics do not measure RAG correctness.

- [Classifier report](reports/final_test_results.csv): ensemble accuracy **92.53%**,
  macro-F1 **92.50%** on the saved BANKING77 test evaluation. These measure intent
  assignment, not RAG correctness.
- [Development acceptance](reports/acceptance/20261211T161524Z/report.json):
  **15/15 authored cases**, zero technical errors, sequential p50 **1.532 s**,
  p95 **12.063 s**. The examples were used during tuning: this is not independent
  accuracy, production OOD recall, a load test, or an SLA.
- [Intent-gate regression, 2026-12-14](reports/acceptance/20261214T152019Z/report.json):
  **17/17 authored cases**, zero technical errors, including the reported withdrawal-fee
  and duplicate-payment failures. In that ten-article version, both returned
  `unsupported` without unrelated fraud guidance. The CPU contract suite passed **43 tests**.
  These are development regressions, not an independent semantic benchmark.
- [77-article regression, 2026-12-14](reports/acceptance/20261214T153045Z/report.json):
  **17/17 authored cases**, zero missing classifier intents and zero technical errors.
  The withdrawal-fee and duplicate-payment examples now produce drafts citing their
  respective new articles. The portable CPU suite passed **44 tests**. This checks
  selected scenarios, not answer quality across all 77 topics.
- [Release validation](reports/checks/release_validation.json): 39 Linux contract
  tests; the local suite had 59 executed tests and 16 HTTP tests skipped in `study`
  and covered separately in Linux.
- [Provider recovery](reports/checks/provider_recovery.json): unavailable LLM returns
  an error without a fabricated draft, classification remains available, readiness recovers.

Semantic review remains pending in the [review sheet](reports/acceptance/20261214T153045Z/human_review.csv).
The GitHub Actions workflow is configured; a hosted CI run has not been verified.
The screenshots above document manually supplied UI examples; they do not establish
a completed automated browser regression suite.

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
images/                  Operator workspace and API screenshots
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
