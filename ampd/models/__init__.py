"""Model registry."""

from .registry import MODEL_REGISTRY, build_model, list_models, register_model
from . import mlp  # noqa: F401  (registers models)

__all__ = ["MODEL_REGISTRY", "build_model", "list_models", "register_model"]
