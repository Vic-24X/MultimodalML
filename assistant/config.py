"""Paths, local model defaults, and runtime settings."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    index_dir: Path = PROJECT_DIR / ".index"
    text_model: Path = PROJECT_DIR / "models" / "multilingual-e5-small"
    image_model: Path = PROJECT_DIR / "models" / "siglip2-base-patch16-224"
    device: str = "auto"
    batch_size: int = 8
    threads: int = 4
