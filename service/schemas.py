"""Public response contract for operator drafts. No automatic-send permission."""
from typing import Literal
from pydantic import BaseModel, Field


class Candidate(BaseModel):
    intent: str
    confidence: float = Field(ge=0, le=1, allow_inf_nan=False)


class Classification(Candidate):
    fallback: bool
    decision: Literal["classified", "review"]
    candidates: list[Candidate]
    model_version: str
    confidence_calibrated: bool = False


class Evidence(BaseModel):
    text: str
    document_id: str
    quote: str


class Source(BaseModel):
    document_id: str
    intent: str
    title: str
    content: str
    requires_human: bool
    version: int = Field(ge=1)
    language: str
    source: str
    status: str
    approved_for_auto_response: bool
    score: float = Field(allow_inf_nan=False)


class Timings(BaseModel):
    classification: float = Field(ge=0)
    retrieval: float = Field(ge=0)
    generation: float = Field(ge=0)
    validation: float = Field(ge=0)
    total: float = Field(ge=0)


class RagResponse(BaseModel):
    request_id: str
    api_contract_version: Literal["1.1"]
    status: Literal["draft", "clarify", "out_of_scope", "unsupported", "escalate"]
    suggested_reply: str | None
    clarification: str | None
    user_message: str | None
    reason: str
    claims: list[Evidence]
    sources: list[Source]
    classification: Classification
    kb_version: str
    retrieved_document_ids: list[str]
    llm_model: str
    prompt_version: str
    prompt_sha256: str
    requires_human_review: Literal[True]
    auto_response_allowed: Literal[False]
    escalate_to_human: bool
    draft_mode: Literal["extractive"]
    evidence_validation: Literal["catalog_ids_resolved_to_source_quotes"]
    semantic_support: Literal["not_verified"]
    knowledge_status: Literal["demo_unverified"]
    routing_assessment: Literal["llm_not_independently_validated"]
    timings_ms: Timings
