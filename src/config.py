"""Load YAML configuration for PigNet."""

from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load pipeline configuration from YAML.

    Args:
        config_path: Path to yaml file; defaults to configs/default.yaml.

    Returns:
        Nested dict of configuration sections.
    """
    if config_path is None:
        root = Path(__file__).resolve().parents[1]
        config_path = str(root / "configs" / "default.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
