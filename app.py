"""Hugging Face Spaces entry point for the Movie Recommender app."""

from src.app.gradio_app import (
    _load_global_artifacts,
    build_app,
)

_load_global_artifacts()
app = build_app()
app.launch()
