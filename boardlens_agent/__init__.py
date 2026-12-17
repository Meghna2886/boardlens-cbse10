"""BoardLens CBSE-10 agent package."""

__version__ = "0.1.0"

try:
  from boardlens_agent.agent import app, root_agent
except ImportError:
  # Allows deterministic core modules and unit tests to be imported in minimal
  # environments before installing optional `google-adk` runtime dependencies.
  app = None  # type: ignore[assignment]
  root_agent = None  # type: ignore[assignment]

__all__ = ["__version__", "app", "root_agent"]
