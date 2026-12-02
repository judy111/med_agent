"""测试始终使用离线 mock 模式，避免误调用真实模型。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ["ALLOW_MOCK_FALLBACK"] = "true"
os.environ["APP_ENV"] = "test"

_TEST_TMP = Path(tempfile.mkdtemp(prefix="med-agent-test-"))
os.environ["MEMORY_DIR"] = str(_TEST_TMP / "memory")
os.environ["REVIEW_QUEUE_PATH"] = str(_TEST_TMP / "review_queue" / "queue.json")

import pytest

from med_agent.config import get_settings
from med_agent.schemas.emr import EMRExtraction


@pytest.fixture(scope="session")
def settings():
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture()
def sample_dialogue_text(settings) -> str:
    return settings.sample_dialogue_path.read_text(encoding="utf-8")


@pytest.fixture()
def sample_extraction(settings) -> EMRExtraction:
    path = settings.sample_dialogue_path.parent / "sample_extraction.json"
    return EMRExtraction.model_validate_json(path.read_text(encoding="utf-8"))
