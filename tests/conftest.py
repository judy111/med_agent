"""测试始终使用离线 mock 模式，避免误调用真实模型。"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

os.environ["LLM_PROVIDER"] = "mock"
os.environ["ALLOW_MOCK_FALLBACK"] = "true"
os.environ["APP_ENV"] = "test"

_TEST_TMP = Path(tempfile.mkdtemp(prefix="med-agent-test-"))
os.environ["MEMORY_DIR"] = str(_TEST_TMP / "memory")
os.environ["REVIEW_QUEUE_PATH"] = str(_TEST_TMP / "review_queue" / "queue.json")
os.environ["SESSION_DIR"] = str(_TEST_TMP / "sessions")

import pytest

from med_agent.config import get_settings
from med_agent.schemas.emr import EMRExtraction


@pytest.fixture(scope="session")
def settings():
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture(autouse=True)
def _reset_metrics():
    from med_agent.metrics import reset_metrics

    reset_metrics()
    yield
    reset_metrics()


@pytest.fixture()
def sample_dialogue_text(settings) -> str:
    return settings.sample_dialogue_path.read_text(encoding="utf-8")


@pytest.fixture()
def sample_extraction(settings) -> EMRExtraction:
    path = settings.sample_dialogue_path.parent / "sample_extraction.json"
    return EMRExtraction.model_validate_json(path.read_text(encoding="utf-8"))


APP_DB_ROLE = "med_app"
APP_DB_PASSWORD = "med_app_test"


def _app_uri(admin_uri: str) -> str:
    parts = urlsplit(admin_uri)
    host = parts.hostname or "127.0.0.1"
    port = f":{parts.port}" if parts.port else ""
    netloc = f"{APP_DB_ROLE}:{APP_DB_PASSWORD}@{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def _ensure_app_role(admin_uri: str) -> None:
    """创建非超级用户应用角色，确保 RLS 真正生效。"""
    import psycopg

    with psycopg.connect(admin_uri) as conn:
        conn.execute(
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_roles WHERE rolname = '{APP_DB_ROLE}'
                ) THEN
                    CREATE ROLE {APP_DB_ROLE} LOGIN PASSWORD '{APP_DB_PASSWORD}'
                        NOSUPERUSER NOBYPASSRLS;
                ELSE
                    ALTER ROLE {APP_DB_ROLE} WITH LOGIN PASSWORD '{APP_DB_PASSWORD}'
                        NOSUPERUSER NOBYPASSRLS;
                END IF;
            END
            $$;
            """
        )
        conn.execute(f"GRANT USAGE ON SCHEMA public TO {APP_DB_ROLE}")
        conn.execute(
            "GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public "
            f"TO {APP_DB_ROLE}"
        )
        conn.execute(
            f"GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {APP_DB_ROLE}"
        )
        conn.execute(
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {APP_DB_ROLE}"
        )
        conn.execute(
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
            f"GRANT USAGE, SELECT ON SEQUENCES TO {APP_DB_ROLE}"
        )


@pytest.fixture(scope="session")
def postgres_admin_url(tmp_path_factory):
    """管理员连接串：用于建表、创建应用角色和清理测试数据。"""
    external = os.environ.get("MEMORY_TEST_DB_URL")
    if external:
        _ensure_app_role(external)
        yield external
        return

    try:
        import pgserver
    except ImportError:
        pytest.skip("需要 MEMORY_TEST_DB_URL，或安装 pgserver 以启用本地集成测试")

    schema_dir = Path(__file__).resolve().parents[1] / "scripts" / "sql"
    base = tmp_path_factory.mktemp("pgserver")
    server = pgserver.get_server(base / "data", cleanup_mode="delete")
    try:
        for script in sorted(schema_dir.glob("*.sql")):
            server.psql(script.read_text(encoding="utf-8"))
        _ensure_app_role(server.get_uri())
        yield server.get_uri()
    finally:
        server.cleanup()


@pytest.fixture(scope="session")
def postgres_url(postgres_admin_url):
    """非超级用户连接串：受 RLS 约束，接近生产应用角色。"""
    return _app_uri(postgres_admin_url)
