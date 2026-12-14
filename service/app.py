"""Stage 1: a real HTTP boundary, with explicit uninitialized pipeline state."""
from uuid import uuid4
import os
import logging
import json
from time import perf_counter
from contextlib import asynccontextmanager
from typing import Literal
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from service.metrics import METRICS, ROUTES
from service.schemas import RagResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

@asynccontextmanager
async def lifespan(app):
    app.state.classifier = app.state.retrieval = app.state.rag = None
    app.state.classifier_error = app.state.retrieval_error = None
    if os.environ.get("SERVICE_MODE") in ("classifier", "retrieval", "rag"):
        try:
            from service.classifier import ExistingEnsemble
            app.state.classifier = ExistingEnsemble()
        except Exception as error:
            app.state.classifier_error = str(error)
            logging.exception("Classifier initialization failed")
    if os.environ.get("SERVICE_MODE") in ("retrieval", "rag"):
        try:
            from service.retrieval import KnowledgeSearch
            app.state.retrieval = KnowledgeSearch()
        except Exception as error:
            app.state.retrieval_error = str(error)
            logging.exception("Knowledge initialization failed")
    if os.environ.get("SERVICE_MODE") == "rag" and app.state.classifier and app.state.retrieval:
        from service.rag import RagPipeline
        app.state.rag = RagPipeline(app.state.classifier, app.state.retrieval)
    yield


app = FastAPI(title="Support Intelligence", version="0.5.0", lifespan=lifespan,
              description="English, single-turn banking support demo. Drafts require human review. See /metrics for process-local telemetry.")
app.state.classifier = None
app.state.classifier_error = None
app.state.retrieval = None
app.state.retrieval_error = None
app.state.rag = None
STATIC = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(STATIC / "index.html", headers={
        "Cache-Control": "no-store",
        "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        "X-Content-Type-Options": "nosniff",
    })


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=4000)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class RetrievalRequest(AnswerRequest):
    method: Literal["bm25", "dense", "hybrid"] = "dense"
    top_k: int = Field(default=3, ge=1, le=5)


@app.middleware("http")
async def identify_request(request: Request, call_next):
    request.state.request_id = str(uuid4())
    started = perf_counter()
    try:
        response = await call_next(request)
    except Exception as error:
        # Response-model validation can fail outside endpoint try/except blocks.
        # Keep a bounded, text-free event and a safe client-facing error contract.
        logging.getLogger("uvicorn.error").error(json.dumps({
            "event": "unhandled_http_error", "error_type": type(error).__name__,
            "request_id": request.state.request_id,
        }))
        response = JSONResponse(status_code=500, content={
            "error": "internal_error", "request_id": request.state.request_id,
            "auto_response_allowed": False,
        })
    elapsed = perf_counter() - started
    response.headers["X-Request-ID"] = request.state.request_id
    response.headers["X-Response-Time-Ms"] = str(round(elapsed * 1000, 2))
    if request.url.path != "/metrics" and not request.url.path.startswith("/static/"):
        route = request.url.path if request.url.path in ROUTES else "other"
        METRICS.observe(route, response.status_code, elapsed)
        if route.startswith("/v1/"):
            logging.getLogger("uvicorn.error").info(json.dumps({
                "event": "http_request", "route": route, "status": response.status_code,
                "duration_ms": round(elapsed * 1000, 2), "request_id": request.state.request_id,
            }))
    return response


@app.get("/metrics", include_in_schema=False)
def metrics():
    return PlainTextResponse(METRICS.render(), media_type="text/plain; version=0.0.4")


@app.get("/health/live")
def live():
    return {"status": "alive", "stage": 4 if os.environ.get("SERVICE_MODE") == "rag" else 3 if os.environ.get("SERVICE_MODE") == "retrieval"
            else 2 if os.environ.get("SERVICE_MODE") == "classifier" else 1}


@app.get("/health/ready", responses={503: {"description": "Pipeline not initialized"}})
def ready():
    if os.environ.get("SERVICE_MODE") == "rag":
        llm_ok = app.state.rag is not None and app.state.rag.llm.probe()
        ok = app.state.classifier is not None and app.state.retrieval is not None and llm_ok
        return JSONResponse(status_code=200 if ok else 503, content={
            "status": "ready" if ok else "not_ready", "stage": 4,
            "ready_for": "rag_drafts" if ok else None, "answer_ready": bool(ok),
            "auto_response_allowed": False, "llm_probe": "model_listing_only",
            "model_version": app.state.classifier.model_version if app.state.classifier else None,
            "kb_version": app.state.retrieval.manifest["kb_version"] if app.state.retrieval else None,
            "components": {"classifier": "ready" if app.state.classifier else "not_ready",
                           "retrieval": "ready" if app.state.retrieval else "not_ready",
                           "llm": "reachable" if llm_ok else "unavailable"},
        })
    if os.environ.get("SERVICE_MODE") == "retrieval":
        ok = app.state.classifier is not None and app.state.retrieval is not None
        return JSONResponse(status_code=200 if ok else 503, content={
            "status": "ready" if ok else "not_ready", "stage": 3,
            "ready_for": "classification_and_retrieval" if ok else None, "answer_ready": False,
            "model_version": app.state.classifier.model_version if app.state.classifier else None,
            "kb_version": app.state.retrieval.manifest["kb_version"] if app.state.retrieval else None,
            "components": {"classifier": "ready" if app.state.classifier else "not_ready",
                           "retrieval": "ready" if app.state.retrieval else "not_ready", "llm": "not_connected"},
            "error": app.state.classifier_error or app.state.retrieval_error,
        })
    if app.state.classifier is not None:
        return {"status": "ready", "stage": 2, "ready_for": "classification",
                "answer_ready": False, "model_version": app.state.classifier.model_version,
                "components": {"classifier": "ready", "retrieval": "not_connected", "llm": "not_connected"}}
    return JSONResponse(status_code=503, content={
        "status": "not_ready", "stage": 2 if os.environ.get("SERVICE_MODE") == "classifier" else 1,
        "error": app.state.classifier_error,
        "components": {"classifier": "not_connected", "retrieval": "not_connected", "llm": "not_connected"},
    })


@app.get("/v1/knowledge")
def knowledge():
    backend = app.state.retrieval
    if backend is None:
        return JSONResponse(status_code=503, content={"error": "retrieval_not_ready"})
    return {"kb_version": backend.manifest["kb_version"], "documents": len(backend.documents),
            "status": "demo_unverified", "supported_intents": [d["intent"] for d in backend.documents]}


@app.post("/v1/retrieve", responses={503: {"description": "Retrieval unavailable"}})
def retrieve(payload: RetrievalRequest, request: Request):
    if app.state.retrieval is None:
        return JSONResponse(status_code=503, content={"error": "retrieval_not_ready",
                                                    "request_id": request.state.request_id})
    try:
        return {"request_id": request.state.request_id,
                **app.state.retrieval.search(payload.text, payload.method, payload.top_k)}
    except Exception:
        logging.exception("Retrieval failed: %s", request.state.request_id)
        return JSONResponse(status_code=503, content={"error": "retrieval_failed",
                                                    "request_id": request.state.request_id})


@app.post("/v1/classify", responses={503: {"description": "Classifier unavailable"}})
def classify(payload: AnswerRequest, request: Request):
    backend = app.state.classifier
    if backend is None:
        return JSONResponse(status_code=503, content={
            "error": "classifier_not_ready", "request_id": request.state.request_id,
        })
    try:
        return {"request_id": request.state.request_id, **backend.classify(payload.text)}
    except Exception:
        logging.exception("Classification failed: %s", request.state.request_id)
        return JSONResponse(status_code=503, content={
            "error": "classification_failed", "request_id": request.state.request_id,
        })


@app.post("/v1/answer", response_model=RagResponse, responses={429: {"description": "Generation busy"},
    502: {"description": "Invalid upstream output or evidence"}, 503: {"description": "Pipeline/provider unavailable"},
    504: {"description": "LLM timeout"}})
def answer(payload: AnswerRequest, request: Request):
    if app.state.rag is not None:
        from service.rag import RagError
        try:
            return {"request_id": request.state.request_id, **app.state.rag.answer(payload.text)}
        except RagError as error:
            return JSONResponse(status_code=error.status, content={
                "error": error.code, "request_id": request.state.request_id,
                "requires_human_review": True, "auto_response_allowed": False,
            })
        except Exception:
            logging.exception("RAG failed: %s", request.state.request_id)
            return JSONResponse(status_code=503, content={"error": "rag_failed",
                "request_id": request.state.request_id, "auto_response_allowed": False})
    # Never present a stub, invented answer or fixed intent as working inference.
    return JSONResponse(status_code=503, content={
        "error": "pipeline_not_initialized", "request_id": request.state.request_id,
        "message": "Stage 1 provides the HTTP boundary. ML/RAG will be connected in subsequent stages.",
    })
