"""Local and process environment configuration helpers."""

from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"


def load_local_environment(env_file: str | Path | None = None) -> bool:
    """Load a local dotenv file without replacing deployment environment values."""
    path = Path(env_file) if env_file is not None else DEFAULT_ENV_FILE
    return load_dotenv(dotenv_path=path, override=False)
