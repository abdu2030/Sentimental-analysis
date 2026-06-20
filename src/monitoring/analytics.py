"""
Prediction Analytics Store.

Logs every prediction to a SQLite database for monitoring, dashboarding,
and drift detection. Provides query helpers to compute:
- Prediction volume over time
- Sentiment class distribution
- Confidence band breakdown
- Latency percentiles
- Domain-specific breakdowns
"""
import sqlite3
import time
import threading
import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from contextlib import contextmanager

from src.utils.logger import get_logger

logger = get_logger("Analytics")

DB_PATH = Path("logs/analytics.db")


class PredictionAnalyticsStore:
    """
    Thread-safe SQLite store for prediction analytics.
    Each prediction is logged as a single row with sentiment outcome,
    confidence, latency, domain, and sarcasm flag.
    """

    CREATE_TABLE_SQL = """
    CREATE TABLE IF NOT EXISTS predictions (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp   TEXT    NOT NULL,
        epoch       REAL    NOT NULL,
        text_len    INTEGER NOT NULL,
        sentiment   TEXT    NOT NULL,
        score       REAL    NOT NULL,
        confidence  TEXT    NOT NULL,
        prob_pos    REAL    NOT NULL,
        prob_neu    REAL    NOT NULL,
        prob_neg    REAL    NOT NULL,
        mode        TEXT    NOT NULL,
        sarcasm     INTEGER NOT NULL DEFAULT 0,
        domain      TEXT    NOT NULL DEFAULT 'default',
        latency_ms  REAL
    );
    CREATE INDEX IF NOT EXISTS idx_epoch     ON predictions(epoch);
    CREATE INDEX IF NOT EXISTS idx_sentiment ON predictions(sentiment);
    CREATE INDEX IF NOT EXISTS idx_domain    ON predictions(domain);
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or DB_PATH)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()
        logger.info(f"PredictionAnalyticsStore ready at {self.db_path}")

    @contextmanager
    def _conn(self):
        with self._lock:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_db(self):
        with self._conn() as conn:
            for stmt in self.CREATE_TABLE_SQL.strip().split(";"):
                s = stmt.strip()
                if s:
                    conn.execute(s)

    def log(
        self,
        result: Dict[str, Any],
        domain: str = "default",
        latency_ms: Optional[float] = None,
    ) -> None:
        """
        Log a single prediction result.

        Args:
            result:     The dict returned by SentimentModule.predict().
            domain:     The active domain name (e.g., 'finance', 'default').
            latency_ms: Time taken for the prediction in milliseconds.
        """
        import time as _time
        now_ts = _time.time()
        now_iso = datetime.datetime.fromtimestamp(now_ts, tz=datetime.timezone.utc).isoformat().replace('+00:00', 'Z')
        probs = result.get("probabilities", {})
        text = result.get("text", "")

        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO predictions
                    (timestamp, epoch, text_len, sentiment, score, confidence,
                     prob_pos, prob_neu, prob_neg, mode, sarcasm, domain, latency_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    now_ts,
                    len(text),
                    result.get("sentiment", "Unknown"),
                    float(result.get("score", 0.0)),
                    result.get("confidence", "Low"),
                    float(probs.get("Positive", 0.0)),
                    float(probs.get("Neutral", 0.0)),
                    float(probs.get("Negative", 0.0)),
                    result.get("mode", "ml_only"),
                    int(result.get("sarcasm_detected", False)),
                    domain,
                    latency_ms,
                ),
            )

    def sentiment_distribution(
        self, since_epoch: Optional[float] = None, domain: Optional[str] = None
    ) -> Dict[str, int]:
        """Return prediction counts per sentiment class."""
        where, params = self._build_filter(since_epoch, domain)
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT sentiment, COUNT(*) as cnt FROM predictions {where} "
                f"GROUP BY sentiment ORDER BY cnt DESC",
                params,
            ).fetchall()
        return {r["sentiment"]: r["cnt"] for r in rows}

    def confidence_distribution(
        self, since_epoch: Optional[float] = None, domain: Optional[str] = None
    ) -> Dict[str, int]:
        """Return prediction counts per confidence band."""
        where, params = self._build_filter(since_epoch, domain)
        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT confidence, COUNT(*) as cnt FROM predictions {where} "
                f"GROUP BY confidence ORDER BY cnt DESC",
                params,
            ).fetchall()
        return {r["confidence"]: r["cnt"] for r in rows}

    def volume_over_time(
        self,
        bucket_seconds: int = 3600,
        since_epoch: Optional[float] = None,
        domain: Optional[str] = None,
    ) -> List[Dict]:
        """Return prediction counts bucketed by time interval."""
        where, params = self._build_filter(since_epoch, domain)
        with self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    CAST(epoch / {bucket_seconds} AS INTEGER) * {bucket_seconds} AS bucket,
                    COUNT(*) as cnt
                FROM predictions {where}
                GROUP BY bucket
                ORDER BY bucket ASC
                """,
                params,
            ).fetchall()
        return [{"bucket_epoch": r["bucket"], "count": r["cnt"]} for r in rows]

    def latency_percentiles(
        self, since_epoch: Optional[float] = None, domain: Optional[str] = None
    ) -> Dict[str, Optional[float]]:
        """Return p50, p95, p99 latency in milliseconds."""
        where, params = self._build_filter(since_epoch, domain)
        where_lat = (where + " AND latency_ms IS NOT NULL").replace(
            "WHERE", "WHERE", 1
        ) if "WHERE" in where else "WHERE latency_ms IS NOT NULL"
        if "WHERE" not in where and where:
            where_lat = where + " AND latency_ms IS NOT NULL"
        elif not where:
            where_lat = "WHERE latency_ms IS NOT NULL"

        with self._conn() as conn:
            rows = conn.execute(
                f"SELECT latency_ms FROM predictions {where_lat} ORDER BY latency_ms ASC",
                params,
            ).fetchall()

        values = [r["latency_ms"] for r in rows]
        if not values:
            return {"p50": None, "p95": None, "p99": None}

        def pct(data, p):
            idx = max(0, int(len(data) * p / 100) - 1)
            return round(data[idx], 3)

        return {"p50": pct(values, 50), "p95": pct(values, 95), "p99": pct(values, 99)}

    def total_predictions(self, since_epoch: Optional[float] = None) -> int:
        """Return total prediction count."""
        where, params = self._build_filter(since_epoch, None)
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) as cnt FROM predictions {where}", params
            ).fetchone()
        return row["cnt"]

    def sarcasm_rate(self, since_epoch: Optional[float] = None) -> float:
        """Return fraction of predictions flagged as sarcasm."""
        total = self.total_predictions(since_epoch)
        if total == 0:
            return 0.0
        where, params = self._build_filter(since_epoch, None)
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) as cnt FROM predictions {where} {'AND' if where else 'WHERE'} sarcasm=1",
                params,
            ).fetchone()
        return round(row["cnt"] / total, 4)

    @staticmethod
    def _build_filter(
        since_epoch: Optional[float], domain: Optional[str]
    ):
        clauses = []
        params = []
        if since_epoch is not None:
            clauses.append("epoch >= ?")
            params.append(since_epoch)
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        return where, params


# Singleton
_store_instance: Optional[PredictionAnalyticsStore] = None
_store_lock = threading.Lock()


def get_analytics_store() -> PredictionAnalyticsStore:
    global _store_instance
    if _store_instance is None:
        with _store_lock:
            if _store_instance is None:
                _store_instance = PredictionAnalyticsStore()
    return _store_instance
