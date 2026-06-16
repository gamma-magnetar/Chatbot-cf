# Internal Copilot — offline edition

A fully self-contained, company-wide knowledge **search engine**. Employees ask in
plain language and get back the most relevant passages from your internal documents,
ranked, each with its source and location.

**No API keys. No external services. No per-query cost.** Embeddings run locally on
your own machine. The only time it touches the network is a one-time model download
(~90MB) the first time you ingest; after that it's completely offline.

## What it is (and isn't)

This is **semantic search**, not a generative chatbot. It does not write prose
answers — it finds and ranks the passages that best match the question, and shows a
highlighted snippet of *why* each matched. For internal knowledge this is often
preferable: every result is real text from a real document, with a source, so there
is nothing to hallucinate and nothing to fact-check.

If you later get an LLM API key, you can add a generation layer on top that reads
these passages and writes a prose answer — the retrieval layer stays exactly the same.

## How the quality is achieved

1. **Local semantic embeddings** — `all-MiniLM-L6-v2` (via sentence-transformers)
   understands meaning, so "time off for a new baby" matches "parental leave" even
   with zero shared keywords.
2. **Structure-aware chunking** — splits on headings, keeps passages coherent, and
   stamps each chunk with its heading breadcrumb so a result still reads as
   "Handbook › Benefits › Parental Leave".
3. **Hybrid retrieval** — semantic vector search *and* SQLite FTS5 keyword (BM25)
   search, fused with Reciprocal Rank Fusion. Catches both meaning-based matches and
   exact terms (error codes, product names) that pure semantics can miss.
4. **Extractive snippets** — for each passage, the sentence(s) closest to the query
   are pulled out as the highlight, so the user sees the relevant bit immediately.

## Stack

| Layer        | Choice                                       |
|--------------|----------------------------------------------|
| Embeddings   | sentence-transformers `all-MiniLM-L6-v2` (local) |
| Vector search| NumPy cosine over in-memory matrix           |
| Keyword      | SQLite FTS5 (BM25)                           |
| Storage      | A single SQLite file (`data/copilot.db`)     |
| Backend      | Python + FastAPI                             |
| Frontend     | Single-file HTML/JS                          |

No Postgres, no Docker, no vector DB to run.

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Ingest your documents (first run downloads the ~90MB model)
python -m app.ingest /path/to/your/docs

# 3. Start the search API
uvicorn app.main:app --reload

# 4. Open frontend/index.html in a browser
```

Supported file types: `.md`, `.txt`, `.html`, `.pdf`.

### Forcing fully-offline mode

After the first ingest the model is cached. To guarantee no network access:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Project layout

```
app/
  config.py              tunables (model, chunk sizes, top-k)
  store.py               SQLite schema, FTS index, embedding blobs
  ingest.py              CLI: load -> chunk -> embed -> store
  main.py                FastAPI search endpoint
  ingestion/
    loaders.py           md/txt/html/pdf -> text
    chunker.py           structure-aware chunking
    embeddings.py        local model wrapper (swappable)
  retrieval/
    retriever.py         vector + keyword + RRF + extractive snippet
frontend/
  index.html             search UI
```

## Tuning

All in `app/config.py`:
- `EMBED_MODEL` — swap for a larger local model (e.g. `all-mpnet-base-v2`, 768-dim,
  higher quality, slower) — also update `EMBED_DIM`.
- `VECTOR_TOP_K` / `KEYWORD_TOP_K` — candidates pulled before fusion.
- `RESULTS_N` — passages returned per query.
- `TARGET_TOKENS` / `MAX_TOKENS` / `OVERLAP_TOKENS` — chunk sizing.

## Adding private / per-department data later

The store keeps an `acl` column on every document and chunk (currently `'public'`),
and every search is ACL-scoped. To restrict content later: tag chunks with group
ids at ingest, and pass the user's groups into `search(...)` instead of `['public']`.
No schema change, no retrieval-logic change.

## A note on scale

Vector search loads authorized embeddings into an in-memory NumPy matrix and scores
with a single matrix multiply. This is simple and fast for up to a few hundred
thousand chunks. Beyond that, swap `load_vector_index` + `_vector_search` for FAISS
or hnswlib — the rest of the system is unaffected.
