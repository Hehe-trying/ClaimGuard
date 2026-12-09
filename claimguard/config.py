from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

load_dotenv(ROOT / ".env")

SEED = 42

CSV_URL = "https://raw.githubusercontent.com/mwitiderrick/insurancedata/master/insurance_claims.csv"
CSV_SHA256 = "309dae61bc98a5b3f5d137d922fe47ecf1aef1f522e0a2de373b2b21eb2b7b36"
LABEL = "fraud_reported"
TEST_SIZE = 200

CLAIM_FACTS: tuple[str, ...] = (
    "incident_type",
    "collision_type",
    "incident_severity",
    "authorities_contacted",
    "police_report_available",
    "witnesses",
    "bodily_injuries",
    "number_of_vehicles_involved",
    "property_damage",
    "incident_hour_of_the_day",
    "incident_date",
    "total_claim_amount",
    "injury_claim",
    "property_claim",
    "vehicle_claim",
    "policy_bind_date",
    "policy_csl",
    "policy_deductable",
    "policy_annual_premium",
    "auto_make",
    "auto_model",
    "auto_year",
)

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
RECORDS_DB = ROOT / ".records" / "claimguard.sqlite"
TRACES_PATH = ROOT / "traces.jsonl"
MODEL_PATH = MODELS_DIR / "classifier.pkl"

THRESHOLDS_VERSION = "1"
HIGH_CLAIM_TO_PREMIUM = 70
EARLY_CLAIM_DAYS = 30
APPROVE_BELOW = 35
ESCALATE_FROM = 70
MODEL_SCORE_MARGIN = 15

PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
}
