import os
import sys
import logging
import json
from datetime import datetime, timezone
from src.utils.config import get_config

class JSONFormatter(logging.Formatter):
    """JSON log formatter for structured logging."""
    
    def format(self, record):
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat().replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "filename": record.filename,
            "line": record.lineno
        }
        # Include extra attributes if provided
        if hasattr(record, "extra_ctx") and isinstance(record.extra_ctx, dict):
            log_data.update(record.extra_ctx)
        elif hasattr(record, "__dict__"):
            # Include custom fields attached directly to record
            custom_keys = set(record.__dict__.keys()) - {
                'args', 'asctime', 'created', 'exc_info', 'exc_text', 'filename',
                'funcName', 'levelname', 'levelno', 'lineno', 'module',
                'msecs', 'message', 'msg', 'name', 'pathname', 'process',
                'processName', 'relativeCreated', 'stack_info', 'thread', 'threadName'
            }
            for k in custom_keys:
                log_data[k] = record.__dict__[k]
                
        return json.dumps(log_data)

class ConsoleFormatter(logging.Formatter):
    """Clean, human-readable console formatter."""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[41m',  # Red background
    }
    RESET = '\033[0m'
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, '')
        timestamp = datetime.fromtimestamp(record.created, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        msg = record.getMessage()
        return f"{timestamp} [{color}{record.levelname}{self.RESET}] {record.name}: {msg}"


def get_logger(name: str) -> logging.Logger:
    """Get a structured logger configured with console and file handlers."""
    config = get_config()
    log_dir = config.get("paths.log_dir", "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    # Avoid duplicate handlers if logger was already initialized
    if logger.handlers:
        return logger
        
    # Console Handler (Human-readable)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(ConsoleFormatter())
    logger.addHandler(console_handler)
    
    # File Handler (Structured JSON)
    log_file = os.path.join(log_dir, "pipeline.jsonl")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(JSONFormatter())
    logger.addHandler(file_handler)
    
    return logger
