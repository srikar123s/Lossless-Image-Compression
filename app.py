"""Vercel ASGI entrypoint; the original Streamlit UI is archived in legacy/."""

from api.index import app

__all__ = ["app"]
