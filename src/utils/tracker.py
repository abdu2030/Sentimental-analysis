import os
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Dict, Any, Optional
import pandas as pd
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger("ExperimentTracker")

class ExperimentTracker:
    """SQLite-backed lightweight experiment tracker for ML runs."""
    
    def __init__(self, db_path: Optional[str] = None):
        config = get_config()
        self.db_path = db_path or config.get("paths.metrics_db_path", "experiments/metrics.db")
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.current_run_id = None
        self._init_db()
        
    def _init_db(self):
        """Create tables if they don't exist."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Runs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                run_name TEXT,
                timestamp TEXT,
                model_version TEXT,
                status TEXT
            )
        """)
        
        # Params table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS params (
                run_id TEXT,
                param_key TEXT,
                param_value TEXT,
                PRIMARY KEY (run_id, param_key),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            )
        """)
        
        # Metrics table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                run_id TEXT,
                metric_key TEXT,
                metric_value REAL,
                PRIMARY KEY (run_id, metric_key),
                FOREIGN KEY (run_id) REFERENCES runs(run_id)
            )
        """)
        
        conn.commit()
        conn.close()
        
    def start_run(self, run_name: str) -> str:
        """Start a new experiment tracking run."""
        self.current_run_id = str(uuid.uuid4())
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO runs (run_id, run_name, timestamp, status) VALUES (?, ?, ?, ?)",
            (self.current_run_id, run_name, timestamp, "RUNNING")
        )
        conn.commit()
        conn.close()
        logger.info(f"Started experiment run '{run_name}' with ID: {self.current_run_id}")
        return self.current_run_id
        
    def log_param(self, key: str, value: Any):
        """Log a parameter key-value pair for the current run."""
        if not self.current_run_id:
            raise RuntimeError("No active experiment run. Call start_run() first.")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO params (run_id, param_key, param_value) VALUES (?, ?, ?)",
            (self.current_run_id, key, str(value))
        )
        conn.commit()
        conn.close()
        
    def log_params(self, params: Dict[str, Any]):
        """Log multiple parameters at once."""
        for k, v in params.items():
            self.log_param(k, v)
            
    def log_metric(self, key: str, value: float):
        """Log a metric key-value pair for the current run."""
        if not self.current_run_id:
            raise RuntimeError("No active experiment run. Call start_run() first.")
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO metrics (run_id, metric_key, metric_value) VALUES (?, ?, ?)",
            (self.current_run_id, key, float(value))
        )
        conn.commit()
        conn.close()
        
    def log_metrics(self, metrics: Dict[str, float]):
        """Log multiple metrics at once."""
        for k, v in metrics.items():
            self.log_metric(k, v)
            
    def end_run(self, model_version: Optional[str] = None, status: str = "FINISHED"):
        """End the current experiment run."""
        if not self.current_run_id:
            raise RuntimeError("No active experiment run to end.")
            
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE runs SET status = ?, model_version = ? WHERE run_id = ?",
            (status, model_version, self.current_run_id)
        )
        conn.commit()
        conn.close()
        logger.info(f"Finished experiment run {self.current_run_id} with status {status}")
        self.current_run_id = None
        
    def get_run_history(self) -> pd.DataFrame:
        """Retrieve full experiment run history as a pandas DataFrame."""
        conn = sqlite3.connect(self.db_path)
        
        runs_df = pd.read_sql_query("SELECT * FROM runs", conn)
        params_df = pd.read_sql_query("SELECT * FROM params", conn)
        metrics_df = pd.read_sql_query("SELECT * FROM metrics", conn)
        
        conn.close()
        
        if runs_df.empty:
            return pd.DataFrame()
            
        # Pivot params and metrics
        params_pivot = params_df.pivot(index='run_id', columns='param_key', values='param_value').reset_index() if not params_df.empty else pd.DataFrame(columns=['run_id'])
        metrics_pivot = metrics_df.pivot(index='run_id', columns='metric_key', values='metric_value').reset_index() if not metrics_df.empty else pd.DataFrame(columns=['run_id'])
        
        # Merge together
        history = pd.merge(runs_df, params_pivot, on='run_id', how='left')
        history = pd.merge(history, metrics_pivot, on='run_id', how='left')
        return history
