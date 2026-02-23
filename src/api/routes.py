"""API routes — /query and /health."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Header, Request
from pydantic import BaseModel

from src.query.handler import query as run_query
from src.query.models import QueryResult

router = APIRouter()


# ----- Request / response models -----

class QueryRequest(BaseModel):
    q: str
    visibility: Literal["public", "all"] = "public"


class HealthResponse(BaseModel):
    status: str
    embedding_provider: str
    llm_provider: str
    db_provider: str


# ----- Routes -----

@router.post("/query", response_model=QueryResult)
async def query_endpoint(
    body: QueryRequest,
    request: Request,
    authorization: str | None = Header(default=None),
):
    """RAG query endpoint.

    Bearer token authorises ``visibility="all"``; without a valid token
    the visibility is silently clamped to ``"public"``.
    """
    settings = request.app.state.settings

    # Auth check — clamp visibility if token doesn't match
    effective_visibility: Literal["public", "all"] = body.visibility
    if effective_visibility == "all":
        token_value = ""
        if authorization and authorization.startswith("Bearer "):
            token_value = authorization[7:]
        if token_value != settings.PRIVATE_TOKEN:
            effective_visibility = "public"

    result = run_query(
        q=body.q,
        visibility=effective_visibility,
        embedding_provider=request.app.state.embedding_provider,
        llm_provider=request.app.state.llm_provider,
        db=request.app.state.db,
        max_context_tokens=settings.MAX_CONTEXT_TOKENS,
    )
    return result


@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    settings = request.app.state.settings
    return HealthResponse(
        status="ok",
        embedding_provider=settings.EMBEDDING_PROVIDER,
        llm_provider=settings.LLM_PROVIDER,
        db_provider="sqlite-vec",
    )
