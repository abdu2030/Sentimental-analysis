import os
import yaml

class Config:
    """Configuration loader for the sentiment analysis system."""
    
    def __init__(self, config_path="configs/config.yaml"):
        self.config_path = config_path
        self.config_dict = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    self.config_dict = yaml.safe_load(f) or {}
            except Exception as e:
                print(f"Error loading configuration file: {e}. Using defaults.")
        else:
            # Try to resolve path relative to project root if called from subfolders
            resolved_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../", config_path))
            if os.path.exists(resolved_path):
                self.config_path = resolved_path
                with open(resolved_path, "r", encoding="utf-8") as f:
                    self.config_dict = yaml.safe_load(f) or {}
            else:
                print(f"Warning: Configuration file not found at {config_path} or {resolved_path}. Using default settings.")
        
    def get(self, key_path: str, default=None):
        """Retrieve config value using dot notation (e.g. 'paths.log_dir')."""
        keys = key_path.split(".")
        val = self.config_dict
        for k in keys:
            if isinstance(val, dict) and k in val:
                val = val[k]
            else:
                return default
        return val

# Singleton helper
_config_instance = None

def get_config(config_path="configs/config.yaml") -> Config:
    """Get the global Config singleton instance."""
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance
