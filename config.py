"""Configuration for the fully-offline internal copilot.

No API keys anywhere. Embeddings run locally via sentence-transformers; storage is
a single SQLite file plus an in-memory NumPy matrix for vector search. The only
network access required is a ONE-TIME model download the first time you run
ingest; after that the system is completely offline.
"""
from pathlib import Path

# --- Paths ---
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DB_PATH = DATA_DIR / "copilot.db"

# --- Embedding model (local) ---
# all-MiniLM-L6-v2: 384-dim, ~90MB, fast on CPU, strong for short-passage search.
EMBED_MODEL = "all-MiniLM-L6-v2"
EMBED_DIM = 384

# --- Chunking ---
TARGET_TOKENS = 450
MAX_TOKENS = 600
OVERLAP_TOKENS = 60

# --- Retrieval tuning ---
VECTOR_TOP_K = 20      # dense candidates pulled before fusion
KEYWORD_TOP_K = 20     # lexical candidates pulled before fusion
RESULTS_N = 5          # ranked passages returned to the user
RRF_K = 60             # Reciprocal Rank Fusion damping constant

DATA_DIR.mkdir(exist_ok=True)
