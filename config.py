import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise EnvironmentError(
        "OPENAI_API_KEY not found.\n"
        "1. Copy .env.example to .env\n"
        "2. Add your OpenAI API key\n"
        "3. Re-run"
    )

# Paths
BASE_DIR        = Path(__file__).parent
PDF_FOLDER      = BASE_DIR / "pdfs"
DB_PATH         = BASE_DIR / "geofaciesrag_db"
COLLECTION_NAME = "geofaciesrag"

# Models — switch between dev and production here only
LLM_MODEL       = "gpt-4o-mini"          # swap to "gpt-4o" for production
VISION_MODEL    = "gpt-4o-mini"          # swap to "gpt-4o" for production
EMBEDDING_MODEL = "text-embedding-3-small"  # swap to "text-embedding-3-large" for production
# WARNING: changing EMBEDDING_MODEL requires deleting geofaciesrag_db/ and re-indexing

LLM_TEMPERATURE  = 0.0
LLM_MAX_TOKENS   = 1500
VISION_MAX_TOKENS = 800
REPORT_MAX_TOKENS = 2000
LLM_STREAMING    = True

# Chunking
CHUNK_SIZE    = 1000
CHUNK_OVERLAP = 150

# Indexing — keep batch size at 5 for 8GB RAM
INDEXING_BATCH_SIZE = 5

# Retrieval
RETRIEVAL_K       = 5
RETRIEVAL_FETCH_K = 20

# Document type auto-tagging from filename
DOC_TYPE_RULES = [
    (["mitchum", "catuneanu", "posamentier", "veeken"],  "textbook"),
    (["seg_", "eage_", "sepm_", "aapg_", "arxiv"],      "published_paper"),
    (["well_", "completion", "mud_log", "dst_"],         "well_report"),
    (["interp_", "seismic_report", "facies_report"],     "interp_report"),
    (["hazard_", "risk_", "geopressure"],                "hazard_report"),
]
DEFAULT_DOC_TYPE = "general"

# UI
APP_TITLE        = "GeoFaciesRAG"
APP_SUBTITLE     = "Seismic Facies Interpretation Assistant"
APP_ICON         = "🌊"
MAX_CHAT_HISTORY = 20