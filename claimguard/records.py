import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from claimguard.schemas import ClaimFacts, ClaimSource, RunRecord, StoredClaim

SCHEMA_VERSION = 1

_RUN_COLUMNS = list(RunRecord.model_fields)


def _column_type(name: str) -> str:
    if name == "thread_id":
        return "TEXT PRIMARY KEY"
    if name in ("fraud_score", "model_score"):
        return "INTEGER"
    return "TEXT"


class RecordStoreMismatch(RuntimeError):
    pass


def source_of(claim_id: str) -> ClaimSource:
    return "new" if claim_id.startswith("N") else "dataset"


class RecordStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS claims ("
                "claim_id TEXT PRIMARY KEY, policy_state TEXT NOT NULL, "
                "facts TEXT NOT NULL, submitted_at TEXT NOT NULL)"
            )
            columns = ", ".join(f"{name} {_column_type(name)}" for name in _RUN_COLUMNS)
            conn.execute(f"CREATE TABLE IF NOT EXISTS runs ({columns})")
            conn.execute("CREATE INDEX IF NOT EXISTS runs_by_claim ON runs (claim_id, created_at)")
            found = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()[
                "value"
            ]
        if found != str(SCHEMA_VERSION):
            raise RecordStoreMismatch(
                f"{path} has records schema version {found}; this code reads version "
                f"{SCHEMA_VERSION}. Move the file aside and run: "
                "uv run python run.py --backfill-records"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")
        finally:
            conn.close()

    def add_claim(self, policy_state: str, facts: ClaimFacts) -> StoredClaim:
        with self._connect() as conn:
            last = conn.execute(
                "SELECT MAX(CAST(SUBSTR(claim_id, 2) AS INTEGER)) AS last FROM claims"
            ).fetchone()["last"]
            claim = StoredClaim(
                claim_id=f"N{(last or 0) + 1:04d}",
                policy_state=policy_state,
                facts=facts,
                submitted_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
            conn.execute(
                "INSERT INTO claims (claim_id, policy_state, facts, submitted_at) "
                "VALUES (?, ?, ?, ?)",
                (claim.claim_id, policy_state, facts.model_dump_json(), claim.submitted_at),
            )
        return claim

    def get_claim(self, claim_id: str) -> StoredClaim | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM claims WHERE claim_id = ?", (claim_id,)).fetchone()
        if row is None:
            return None
        return StoredClaim(
            claim_id=row["claim_id"],
            policy_state=row["policy_state"],
            facts=ClaimFacts.model_validate_json(row["facts"]),
            submitted_at=row["submitted_at"],
        )

    def save_run(self, run: RunRecord) -> None:
        marks = ", ".join("?" for _ in _RUN_COLUMNS)
        values = [getattr(run, name) for name in _RUN_COLUMNS]
        with self._connect() as conn:
            conn.execute(
                f"INSERT OR REPLACE INTO runs ({', '.join(_RUN_COLUMNS)}) VALUES ({marks})",
                values,
            )

    def runs_for(self, claim_id: str) -> list[RunRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs WHERE claim_id = ? ORDER BY created_at DESC", (claim_id,)
            ).fetchall()
        return [RunRecord.model_validate(dict(row)) for row in rows]
