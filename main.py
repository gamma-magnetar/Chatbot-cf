"""FastAPI server. Serves ranked passages from the offline index.

Endpoints:
  GET  /health        -> liveness
  POST /api/search    -> {question} -> {results: [...]}

No external calls. Everything runs against the local SQLite store and the local
embedding model. v1 treats every request as the 'public' ACL; pass real groups
here once SSO is wired up.
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .retrieval.retriever import search
from .store import connect

app = FastAPI(title="Internal Copilot (offline)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PUBLIC_ACLS = ["public"]


class SearchRequest(BaseModel):
    question: str


class Result(BaseModel):
    rank: int
    title: str
    heading_path: str
    uri: str
    source: str
    snippet: str
    passage: str


class SearchResponse(BaseModel):
    results: list[Result]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/search", response_model=SearchResponse)
def do_search(req: SearchRequest) -> SearchResponse:
    conn = connect()
    try:
        results = search(conn, req.question, PUBLIC_ACLS)
    finally:
        conn.close()
    return SearchResponse(results=results)
