import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from claimguard.schemas import (
    ClaimFacts,
    ClaimFilters,
    ClaimSource,
    ClaimStatus,
    ClaimSummary,
    RunRecord,
    StoredClaim,
)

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


def filter_claims(claims: list[ClaimSummary], filters: ClaimFilters) -> list[ClaimSummary]:
    kept = []
    for claim in claims:
        run = claim.latest_run
        if filters.status and claim.status != filters.status:
            continue
        if filters.resolution and (run is None or run.resolution != filters.resolution):
            continue
        if filters.decided_by == "adjuster":
            if run is None or run.review_decision is None:
                continue
        elif filters.decided_by and (
            run is None or run.review_decision is not None or run.decided_by != filters.decided_by
        ):
            continue
        if filters.severity and claim.incident_severity != filters.severity:
            continue
        if filters.state and claim.policy_state != filters.state:
            continue
        if filters.source and claim.source != filters.source:
            continue
        if filters.q and filters.q.lower() not in claim.claim_id.lower():
            continue
        received_on = claim.received_at[:10]
        if filters.received_from and received_on < filters.received_from.isoformat():
            continue
        if filters.received_to and received_on > filters.received_to.isoformat():
            continue
        kept.append(claim)
    return kept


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
                "uv run python run.py --backfill-records. Delete .records/ only together "
                "with .checkpoints/, or backfill before filing new claims"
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
                "SELECT MAX(CAST(SUBSTR(claim_id, 2) AS INTEGER)) AS last FROM "
                "(SELECT claim_id FROM claims UNION ALL "
                "SELECT claim_id FROM runs WHERE claim_id LIKE 'N%')"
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

    def restore_claim(self, claim: StoredClaim) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO claims (claim_id, policy_state, facts, submitted_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    claim.claim_id,
                    claim.policy_state,
                    claim.facts.model_dump_json(),
                    claim.submitted_at,
                ),
            )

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
                "SELECT * FROM runs WHERE claim_id = ? ORDER BY created_at DESC, thread_id DESC",
                (claim_id,),
            ).fetchall()
        return [RunRecord.model_validate(dict(row)) for row in rows]

    def claim_summaries(self) -> list[ClaimSummary]:
        with self._connect() as conn:
            claim_rows = conn.execute("SELECT * FROM claims").fetchall()
            run_rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC, thread_id DESC"
            ).fetchall()
        stored = {row["claim_id"]: row for row in claim_rows}
        runs_by_claim: dict[str, list[RunRecord]] = {}
        for row in run_rows:
            run = RunRecord.model_validate(dict(row))
            runs_by_claim.setdefault(run.claim_id, []).append(run)
        summaries = []
        for claim_id in stored.keys() | runs_by_claim.keys():
            runs = runs_by_claim.get(claim_id, [])
            latest = runs[0] if runs else None
            if latest is not None:
                severity = latest.incident_severity
                policy_state = latest.policy_state
                status: ClaimStatus = latest.status
            else:
                facts = ClaimFacts.model_validate_json(stored[claim_id]["facts"])
                severity = facts.incident_severity
                policy_state = stored[claim_id]["policy_state"]
                status = "received"
            if claim_id in stored:
                received_at = stored[claim_id]["submitted_at"]
            else:
                received_at = runs[-1].created_at
            summaries.append(
                ClaimSummary(
                    claim_id=claim_id,
                    source=source_of(claim_id),
                    status=status,
                    incident_severity=severity,
                    policy_state=policy_state,
                    received_at=received_at,
                    latest_run=latest,
                )
            )
        return sorted(
            summaries,
            key=lambda s: (
                s.latest_run.updated_at if s.latest_run else s.received_at,
                s.claim_id,
            ),
            reverse=True,
        )
