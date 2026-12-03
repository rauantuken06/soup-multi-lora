"""Builds the production training engine.

Phase 1: no real engine exists yet, so this returns ``UnavailableEngine`` and
the service reports not-ready. There is deliberately no fallback to a fake.
"""

from __future__ import annotations

from src.core.config import Settings
from src.engine.interfaces import TrainingEngine, UnavailableEngine


def build_production_engine(settings: Settings) -> TrainingEngine:
    return UnavailableEngine("Phase 1: GPU training engine not implemented yet")
