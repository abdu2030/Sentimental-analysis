import os
import sqlite3
import json
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Tuple
from src.utils.config import get_config
from src.utils.logger import get_logger

logger = get_logger("ModelRegistry")

class ModelRegistry:
    """Service to track, version, and load model artifacts."""
    
    def __init__(self, db_path: Optional[str] = None):
        config = get_config()
        self.registry_dir = config.get("paths.model_dir", "models/trained")
        os.makedirs(self.registry_dir, exist_ok=True)
        
        self.db_path = db_path or os.path.join(self.registry_dir, "model_registry.db")
        self._init_db()
        
    def _init_db(self):
        """Initialize the model registry database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS registry (
                version TEXT PRIMARY KEY,
                timestamp TEXT,
                model_path TEXT,
                vectorizer_path TEXT,
                metadata TEXT,
                is_active INTEGER DEFAULT 0
            )
        """)
        conn.commit()
        conn.close()
        
    def register_model(
        self, 
        version: str, 
        model_path: str, 
        vectorizer_path: str, 
        metadata: Dict[str, Any] = None
    ) -> bool:
        """Register a new model version in the registry."""
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

        metadata_str = json.dumps(metadata or {})
        
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Deactivate other models if this is marked active
            cursor.execute(
                "INSERT OR REPLACE INTO registry (version, timestamp, model_path, vectorizer_path, metadata) VALUES (?, ?, ?, ?, ?)",
                (version, timestamp, model_path, vectorizer_path, metadata_str)
            )
            conn.commit()
            conn.close()
            logger.info(f"Successfully registered model version '{version}' in the registry.")
            return True
        except Exception as e:
            logger.error(f"Failed to register model: {e}")
            return False
            
    def set_active_version(self, version: str) -> bool:
        """Mark a specific model version as the active production model."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Verify version exists
            cursor.execute("SELECT 1 FROM registry WHERE version = ?", (version,))
            if not cursor.fetchone():
                logger.error(f"Cannot set active version. Version '{version}' does not exist.")
                conn.close()
                return False
                
            cursor.execute("UPDATE registry SET is_active = 0")
            cursor.execute("UPDATE registry SET is_active = 1 WHERE version = ?", (version,))
            conn.commit()
            conn.close()
            logger.info(f"Model version '{version}' is now marked as active.")
            return True
        except Exception as e:
            logger.error(f"Failed to set active version: {e}")
            return False
            
    def get_active_version(self) -> Optional[Tuple[str, str, str]]:
        """Get paths for the active model. Returns (version, model_path, vectorizer_path)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT version, model_path, vectorizer_path FROM registry WHERE is_active = 1")
        row = cursor.fetchone()
        conn.close()
        return row
        
    def get_version_paths(self, version: str) -> Optional[Tuple[str, str]]:
        """Get (model_path, vectorizer_path) for a specific version."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT model_path, vectorizer_path FROM registry WHERE version = ?", (version,))
        row = cursor.fetchone()
        conn.close()
        return row
        
    def get_latest_version(self) -> Optional[str]:
        """Get the latest registered model version string (lexicographically or latest registered)."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT version FROM registry ORDER BY timestamp DESC LIMIT 1")
        row = cursor.fetchone()
        conn.close()
        return row[0] if row else None
        
    def list_models(self) -> List[Dict[str, Any]]:
        """List all models in the registry."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT version, timestamp, model_path, vectorizer_path, metadata, is_active FROM registry")
        rows = cursor.fetchall()
        conn.close()
        
        models = []
        for r in rows:
            models.append({
                "version": r[0],
                "timestamp": r[1],
                "model_path": r[2],
                "vectorizer_path": r[3],
                "metadata": json.loads(r[4]),
                "is_active": bool(r[5])
            })
        return models
