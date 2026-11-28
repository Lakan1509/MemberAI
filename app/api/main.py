"""ASGI entry point for the online recommendation service."""
from memberai.api import app, create_app

__all__ = ["app", "create_app"]
