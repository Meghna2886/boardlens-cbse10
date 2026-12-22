"""Runtime configuration and secure secret loading for BoardLens CBSE-10.

No API keys or credentials are stored in source control. Secrets are loaded
from Google Cloud Secret Manager when configured, falling back to environment
variables for local development.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

PLACEHOLDER_VALUES = frozenset({
    "",
    "your-api-key-here",
    "replace-me",
    "changeme",
})


@dataclass(frozen=True)
class Settings:
  """Immutable application settings resolved from environment variables."""

  fast_model: str = "gemini-3.5-flash-lite"
  reasoning_model: str = "gemini-3.8-flash"
  ocr_model: str = "gemini-3.5-flash-lite"
  ocr_fallback_model: str = "gemini-3.8-flash"

  use_vertexai: bool = False
  gcp_project: str = ""
  gcp_location: str = "us-central1"
  gemini_secret_id: str = ""

  ocr_confidence_threshold: float = 0.80
  ocr_pdf_pages_per_chunk: int = 4
  ocr_max_inline_mb: float = 18.0

  history_db_path: Path = Path("./boardlens_history.db")
  session_db_url: str = "sqlite+aiosqlite:///./boardlens_sessions.db"
  log_level: str = "INFO"

  @property
  def ocr_max_inline_bytes(self) -> int:
    """Maximum byte size sent inline before switching to the Gemini Files API."""
    return int(self.ocr_max_inline_mb * 1024 * 1024)


def _parse_bool(value: str | None, default: bool = False) -> bool:
  if value is None:
    return default
  return value.strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
  """Loads and caches settings from environment variables (and optional .env)."""
  try:
    from dotenv import load_dotenv  # pylint: disable=import-outside-toplevel

    load_dotenv(override=False)
  except ImportError:
    pass

  return Settings(
      fast_model=os.environ.get("BOARDLENS_FAST_MODEL", "gemini-3.5-flash-lite"),
      reasoning_model=os.environ.get(
          "BOARDLENS_REASONING_MODEL", "gemini-3.8-flash"
      ),
      ocr_model=os.environ.get("BOARDLENS_OCR_MODEL", "gemini-3.5-flash-lite"),
      ocr_fallback_model=os.environ.get(
          "BOARDLENS_OCR_FALLBACK_MODEL", "gemini-3.8-flash"
      ),
      use_vertexai=_parse_bool(os.environ.get("GOOGLE_GENAI_USE_VERTEXAI")),
      gcp_project=os.environ.get("GOOGLE_CLOUD_PROJECT", ""),
      gcp_location=os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1"),
      gemini_secret_id=os.environ.get("BOARDLENS_GEMINI_SECRET_ID", ""),
      ocr_confidence_threshold=float(
          os.environ.get("BOARDLENS_OCR_CONFIDENCE_THRESHOLD", "0.80")
      ),
      ocr_pdf_pages_per_chunk=int(
          os.environ.get("BOARDLENS_OCR_PDF_PAGES_PER_CHUNK", "4")
      ),
      ocr_max_inline_mb=float(
          os.environ.get("BOARDLENS_OCR_MAX_INLINE_MB", "18")
      ),
      history_db_path=Path(
          os.environ.get("BOARDLENS_HISTORY_DB_PATH", "./boardlens_history.db")
      ),
      session_db_url=os.environ.get(
          "BOARDLENS_SESSION_DB_URL",
          "sqlite+aiosqlite:///./boardlens_sessions.db",
      ),
      log_level=os.environ.get("BOARDLENS_LOG_LEVEL", "INFO"),
  )


def fetch_secret(
    secret_id: str,
    env_var_fallback: str,
    project_id: str | None = None,
) -> str | None:
  """Retrieves a secret from GCP Secret Manager with environment-var fallback.

  Args:
    secret_id: Secret Manager secret name (without project prefix).
    env_var_fallback: Environment variable name checked when Secret Manager is
      not configured.
    project_id: Optional GCP project ID hosting the secret.

  Returns:
    The resolved non-placeholder secret string, or None if unavailable.
  """
  if secret_id and project_id:
    try:
      from google.cloud import secretmanager  # pylint: disable=import-outside-toplevel

      client = secretmanager.SecretManagerServiceClient()
      resource_name = (
          f"projects/{project_id}/secrets/{secret_id}/versions/latest"
      )
      response = client.access_secret_version(request={"name": resource_name})
      secret_value = response.payload.data.decode("utf-8").strip()
      if secret_value.lower() not in PLACEHOLDER_VALUES:
        return secret_value
    except Exception:  # pylint: disable=broad-exception-caught
      # Fall through to env var lookup so callers receive a clean error path.
      pass

  env_value = os.environ.get(env_var_fallback, "").strip()
  if env_value.lower() in PLACEHOLDER_VALUES:
    return None
  return env_value


def get_gemini_api_key(settings: Settings | None = None) -> str | None:
  """Resolves the Gemini API key using Secret Manager or GEMINI_API_KEY."""
  cfg = settings or get_settings()
  return fetch_secret(
      secret_id=cfg.gemini_secret_id,
      env_var_fallback="GEMINI_API_KEY",
      project_id=cfg.gcp_project or None,
  )
