"""Shared pytest fixtures."""
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import DATABASE_URL  # noqa: E402


@pytest.fixture(scope="session")
def engine():
    return create_engine(DATABASE_URL)
