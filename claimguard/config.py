from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SEED = 42

DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "raw" / "insurance_claims.csv"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_CSV = PROCESSED_DIR / "train.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
POLICIES_DIR = DATA_DIR / "policies"

CHROMA_DIR = ROOT / ".chroma"
CACHE_DIR = ROOT / ".cache"
LLM_CACHE_DIR = CACHE_DIR / "llm"
MODELS_DIR = CACHE_DIR / "models"
CHECKPOINT_DB = ROOT / ".checkpoints" / "claimguard.sqlite"
TRACES_PATH = ROOT / "traces.jsonl"
