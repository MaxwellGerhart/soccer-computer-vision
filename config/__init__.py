"""Configuration module for Soccer Computer Vision project."""

import yaml
from pathlib import Path
from typing import Any, Dict

# Default config path
CONFIG_PATH = Path(__file__).parent / "settings.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to the configuration YAML file.
        
    Returns:
        Dictionary containing configuration settings.
    """
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def get_config() -> Dict[str, Any]:
    """Get the default configuration.
    
    Returns:
        Dictionary containing configuration settings.
    """
    return load_config(CONFIG_PATH)


# Load config on import
CONFIG = get_config()
