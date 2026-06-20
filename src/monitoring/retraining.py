"""
Automatic Retraining Pipeline.

Monitors the drift detector output and triggers a full model retraining
cycle when drift severity exceeds a configurable threshold. Designed
to run as a background thread inside the FastAPI server or as a
standalone cron job.

Workflow:
  1. Poll the analytics store every `check_interval_seconds`.
  2. Run DriftDetector.detect() against the live prediction window.
  3. If drift level >= trigger_level ("MODERATE" or "SEVERE"), initiate
     a retraining cycle using the latest SentimentModule configuration.
  4. On success, save the new pipeline via ModelVersionRegistry and
     record the event in a SQLite retraining log.
  5. Reset the drift window by recording the retraining timestamp.
"""
import threading
import datetime
import sqlite3
import time
import traceback
from pathlib import Path
from typing import Optional, Dict, Any

from src.utils.logger import get_logger

logger = get_logger("RetrainingPipeline")

RETRAIN_LOG_DB = Path("logs/retraining.db")

DRIFT_LEVEL_ORDER = {"OK": 0, "WARNING": 1, "MODERATE": 2, "SEVERE": 3}


# ── Retraining Event Log ──────────────────────────────────────────────────────

class RetrainingLog:
    """SQLite log for all retraining events — successes and failures."""

    CREATE_SQL = """
    CREATE TABLE IF NOT EXISTS retraining_events (
        id             INTEGER PRIMARY KEY AUTOINCREMENT,
        triggered_at   TEXT    NOT NULL,
        trigger_reason TEXT    NOT NULL,
        drift_level    TEXT    NOT NULL,
        max_psi        REAL    NOT NULL,
        status         TEXT    NOT NULL,
        model_path     TEXT,
        duration_s     REAL,
        error_msg      TEXT
    );
    """

    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path or RETRAIN_LOG_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self):
        with self._conn() as conn:
            conn.execute(self.CREATE_SQL)

    def _conn(self):
        import contextlib
        @contextlib.contextmanager
        def _ctx():
            with self._lock:
                conn = sqlite3.connect(str(self.db_path))
                conn.row_factory = sqlite3.Row
                try:
                    yield conn
                    conn.commit()
                finally:
                    conn.close()
        return _ctx()

    def record(
        self,
        trigger_reason: str,
        drift_level: str,
        max_psi: float,
        status: str,
        model_path: Optional[str] = None,
        duration_s: Optional[float] = None,
        error_msg: Optional[str] = None,
    ) -> int:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
        with self._conn() as conn:
            cursor = conn.execute(
                """
                INSERT INTO retraining_events
                    (triggered_at, trigger_reason, drift_level, max_psi,
                     status, model_path, duration_s, error_msg)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (now, trigger_reason, drift_level, max_psi,
                 status, model_path, duration_s, error_msg),
            )
            return cursor.lastrowid

    def recent(self, n: int = 10):
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM retraining_events ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
        return [dict(r) for r in rows]

    def count(self) -> int:
        with self._conn() as conn:
            return conn.execute("SELECT COUNT(*) FROM retraining_events").fetchone()[0]


# ── Retraining Runner ─────────────────────────────────────────────────────────

def run_retraining(module_factory, model_registry, report) -> Dict[str, Any]:
    """
    Execute a full retraining cycle.

    Args:
        module_factory: Zero-arg callable that returns a fresh SentimentModule
                        configured for training (same config as production).
        model_registry: ModelVersionRegistry instance for saving the new model.
        report:         DriftReport that triggered this run.

    Returns:
        Dict with status, model_path, and duration_s.
    """
    t0 = time.perf_counter()
    logger.info(
        f"Retraining triggered: drift_level={report.level}, max_psi={report.max_psi:.4f}"
    )

    try:
        module = module_factory()
        module.preprocess()
        module.vectorize()
        module.build_model()
        module.train()

        path = model_registry.save(module)
        duration = time.perf_counter() - t0

        logger.info(f"Retraining complete in {duration:.1f}s — saved to {path}")
        return {"status": "success", "model_path": str(path), "duration_s": round(duration, 2)}

    except Exception as exc:
        duration = time.perf_counter() - t0
        logger.error(f"Retraining FAILED after {duration:.1f}s: {exc}")
        logger.debug(traceback.format_exc())
        return {"status": "failed", "model_path": None,
                "duration_s": round(duration, 2), "error": str(exc)}


# ── Retraining Scheduler ──────────────────────────────────────────────────────

class RetrainingScheduler:
    """
    Background thread that periodically checks for drift and triggers
    retraining when the configured threshold is met.

    Args:
        analytics_store:      PredictionAnalyticsStore for live data.
        drift_detector:       DriftDetector instance with reference distributions.
        model_registry:       ModelVersionRegistry for saving new models.
        module_factory:       Zero-arg callable that returns a fresh SentimentModule.
        trigger_level:        Minimum drift level to trigger retraining
                              ("WARNING", "MODERATE", or "SEVERE").
        check_interval_s:     Seconds between drift checks (default: 3600 = 1 hour).
        window_hours:         Analytics window to check drift against (default: 24h).
        cooldown_s:           Minimum seconds between consecutive retraining runs
                              to prevent thrashing (default: 7200 = 2 hours).
        retrain_log:          Optional RetrainingLog for event persistence.
        on_retrain_success:   Optional callback(model_path) invoked after success.
    """

    def __init__(
        self,
        analytics_store,
        drift_detector,
        model_registry,
        module_factory,
        trigger_level: str = "MODERATE",
        check_interval_s: int = 3600,
        window_hours: float = 24.0,
        cooldown_s: int = 7200,
        retrain_log: Optional[RetrainingLog] = None,
        on_retrain_success=None,
    ):
        if trigger_level not in DRIFT_LEVEL_ORDER:
            raise ValueError(f"trigger_level must be one of {list(DRIFT_LEVEL_ORDER)}")

        self.analytics       = analytics_store
        self.detector        = drift_detector
        self.registry        = model_registry
        self.factory         = module_factory
        self.trigger_level   = trigger_level
        self.check_interval  = check_interval_s
        self.window_hours    = window_hours
        self.cooldown        = cooldown_s
        self.log             = retrain_log or RetrainingLog()
        self.on_success      = on_retrain_success

        self._thread: Optional[threading.Thread] = None
        self._stop_evt = threading.Event()
        self._last_retrain_ts: float = 0.0
        self._lock = threading.Lock()

        logger.info(
            f"RetrainingScheduler configured: trigger={trigger_level}, "
            f"interval={check_interval_s}s, cooldown={cooldown_s}s"
        )

    def start(self):
        """Start the background monitoring thread (non-blocking)."""
        if self._thread and self._thread.is_alive():
            logger.warning("RetrainingScheduler already running.")
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="RetrainingScheduler", daemon=True
        )
        self._thread.start()
        logger.info("RetrainingScheduler started.")

    def stop(self, timeout: float = 5.0):
        """Signal the background thread to stop and wait for it."""
        self._stop_evt.set()
        if self._thread:
            self._thread.join(timeout=timeout)
        logger.info("RetrainingScheduler stopped.")

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def check_and_maybe_retrain(self) -> Dict[str, Any]:
        """
        Run a single drift check and trigger retraining if warranted.
        Can be called manually (e.g., from a cron endpoint) in addition to
        the background thread.

        Returns a dict describing the check outcome.
        """
        report = self.detector.detect(self.analytics, window_hours=self.window_hours)
        outcome = {
            "drift_level":      report.level,
            "max_psi":          report.max_psi,
            "kl_divergence":    report.kl_divergence,
            "live_n":           report.live_n,
            "retrained":        False,
            "retrain_result":   None,
            "skipped_reason":   None,
        }

        trigger_rank = DRIFT_LEVEL_ORDER[self.trigger_level]
        report_rank  = DRIFT_LEVEL_ORDER[report.level]

        if report_rank < trigger_rank:
            outcome["skipped_reason"] = f"drift_level={report.level} < trigger={self.trigger_level}"
            return outcome

        # Cooldown guard
        with self._lock:
            elapsed = time.time() - self._last_retrain_ts
            if elapsed < self.cooldown:
                remaining = round(self.cooldown - elapsed)
                outcome["skipped_reason"] = f"cooldown active ({remaining}s remaining)"
                return outcome
            self._last_retrain_ts = time.time()

        # Insufficient live data guard
        if report.live_n < 50:
            outcome["skipped_reason"] = f"insufficient live data (n={report.live_n} < 50)"
            with self._lock:
                self._last_retrain_ts = 0.0  # Release cooldown slot
            return outcome

        logger.info(f"Drift threshold exceeded — initiating retraining (live_n={report.live_n})")
        result = run_retraining(self.factory, self.registry, report)
        outcome["retrained"]      = True
        outcome["retrain_result"] = result

        self.log.record(
            trigger_reason="drift_threshold_exceeded",
            drift_level=report.level,
            max_psi=report.max_psi,
            status=result["status"],
            model_path=result.get("model_path"),
            duration_s=result.get("duration_s"),
            error_msg=result.get("error"),
        )

        if result["status"] == "success" and self.on_success:
            try:
                self.on_success(result["model_path"])
            except Exception as cb_exc:
                logger.warning(f"on_retrain_success callback failed: {cb_exc}")

        return outcome

    def _run_loop(self):
        logger.info(f"Drift check loop starting (interval={self.check_interval}s).")
        while not self._stop_evt.is_set():
            try:
                outcome = self.check_and_maybe_retrain()
                logger.info(
                    f"Drift check: level={outcome['drift_level']}, "
                    f"retrained={outcome['retrained']}, "
                    f"skipped={outcome.get('skipped_reason') or 'N/A'}"
                )
            except Exception as exc:
                logger.error(f"Drift check loop error: {exc}")
                logger.debug(traceback.format_exc())

            self._stop_evt.wait(timeout=self.check_interval)

        logger.info("Drift check loop exited.")
