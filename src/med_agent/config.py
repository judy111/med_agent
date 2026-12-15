"""应用配置。

开发环境默认走 DeepSeek 的 OpenAI 兼容接口；生产环境把 LLM_PROVIDER 改为
local 并指向医院内网模型即可，业务代码不需要修改。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "production", "test"] = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    log_level: str = "INFO"
    max_dialogue_chars: int = 50_000

    # 上下文预算与抽取式压缩。<=0 表示不限制。
    llm_max_prompt_tokens: int = 48_000
    extraction_max_context_chars: int = 24_000
    extraction_max_context_turns: int = 40
    validator_max_context_chars: int = 16_000
    validator_max_context_turns: int = 40
    rag_max_context_chars: int = 6_000
    rag_patient_context_max_items: int = 10
    memory_prompt_max_items: int = 20

    # 复核证据增强：进入人工复核时自动附上相关指南片段。
    review_evidence_enabled: bool = True
    review_evidence_top_k: int = 3

    llm_provider: Literal["deepseek", "local", "mock"] = "deepseek"
    llm_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("LLM_API_KEY", "DEEPSEEK_API_KEY"),
    )
    llm_base_url: str = Field(
        default="https://api.deepseek.com/v1",
        validation_alias=AliasChoices("LLM_BASE_URL", "DEEPSEEK_BASE_URL"),
    )
    llm_model: str = Field(
        default="deepseek-chat",
        validation_alias=AliasChoices("LLM_MODEL", "DEEPSEEK_MODEL"),
    )
    llm_temperature: float = 0.1
    llm_timeout: float = 120.0
    llm_max_tokens: int = 4096
    allow_mock_fallback: bool = True

    # 可选：OpenAI 兼容 embedding 服务。不配置则只用 BM25。
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("EMBEDDING_API_KEY"),
    )

    guideline_dir: Path = PACKAGE_DIR / "data" / "guidelines"
    sample_dialogue_path: Path = PACKAGE_DIR / "data" / "samples" / "dialogue_hypertension.txt"
    drug_lexicon_path: Path = PACKAGE_DIR / "data" / "drugs_cardiovascular.yaml"
    icd10_path: Path = PACKAGE_DIR / "data" / "icd10_cardiovascular.yaml"
    drug_interaction_path: Path = PACKAGE_DIR / "data" / "drug_interactions.yaml"
    memory_dir: Path = PACKAGE_DIR / "data" / "memory"
    review_queue_path: Path = PACKAGE_DIR / "data" / "review_queue" / "queue.json"
    memory_enabled: bool = True

    # 记忆后端：json 为演示实现；postgres 为生产实现；dual 为迁移期双写。
    memory_backend: Literal["json", "postgres", "dual"] = "json"
    memory_db_url: str = ""
    memory_tenant_id: str = "default"
    memory_pool_min_size: int = 1
    memory_pool_max_size: int = 4
    # dual 模式：影子读比对 + 按租户灰度切读。
    memory_shadow_read: bool = True
    memory_read_source: Literal["json", "postgres"] = "json"
    memory_postgres_read_tenants: str = ""
    memory_recall_max_items: int = 20
    # 进程内召回缓存；0 表示关闭。多进程部署时仅作单 worker 优化。
    memory_cache_ttl_seconds: int = 30
    memory_cache_max_entries: int = 256
    memory_ttl_days: int = 0
    memory_encryption_key_id: str = ""

    # 会话管理：json 为演示实现（checkpointer 进程内）；postgres 为生产实现。
    session_enabled: bool = True
    session_backend: Literal["json", "postgres"] = "json"
    session_dir: Path = PACKAGE_DIR / "data" / "sessions"
    session_db_url: str = ""
    session_tenant_id: str = "default"
    session_ttl_minutes: int = 30
    session_max_lifetime_hours: int = 24
    session_context_max_turns: int = 6
    session_context_max_chars: int = 6000
    session_encryption_key_id: str = ""
    session_cleanup_interval_seconds: int = 300
    # checkpointer 建表属于迁移动作，默认由 DBA/初始化脚本执行。
    session_checkpointer_setup: bool = False
    # 会话运营告警阈值。
    session_alert_enabled: bool = True
    session_waiting_review_alert_threshold: int = 50
    session_resume_min_samples: int = 10
    session_resume_error_rate: float = 0.05

    # API RBAC：viewer 只读 / doctor 可写与裁决 / admin 含运维指标。
    # 生产必须开启；key 格式见 security.parse_api_keys。
    rbac_enabled: bool = False
    rbac_api_keys: str = ""

    # 记忆运营告警阈值；在 /api/metrics 抓取或 /api/memory/alerts 时评估。
    memory_alert_enabled: bool = True
    memory_alert_min_samples: int = 10
    memory_alert_recall_p95_ms: float = 200.0
    memory_alert_error_rate: float = 0.05
    memory_alert_shadow_mismatch_rate: float = 0.05
    memory_alert_shadow_min_samples: int = 20
    memory_alert_conflict_backlog: int = 50

    max_reextract_rounds: int = 1
    max_reextract_fields: int = 4
    high_risk_confidence_threshold: float = 0.55

    # RAG 置信度阈值：低于阈值时拒答，不把不可靠片段塞给医生。
    rag_min_bm25_score: float = 0.5
    rag_min_dense_score: float = 0.25

    @property
    def is_mock(self) -> bool:
        """是否使用离线演示模型。

        - 显式设置 mock：一定使用；
        - DeepSeek 未配置 Key 且允许降级：使用 mock，避免本地打不开页面；
        - 内网 local 模型通常不需要 Key，因此不因缺 Key 而降级。
        """
        if self.llm_provider == "mock":
            return True
        return bool(
            self.llm_provider == "deepseek"
            and not self.llm_api_key
            and self.allow_mock_fallback
        )

    @property
    def active_provider(self) -> str:
        if self.is_mock:
            return "mock"
        return self.llm_provider

    @property
    def provider_label(self) -> str:
        if self.is_mock:
            return "离线演示模式"
        if self.llm_provider == "deepseek":
            return "DeepSeek"
        return "医院内网模型"

    @property
    def dense_embeddings_enabled(self) -> bool:
        return bool(self.embedding_base_url and self.embedding_model)

    def public_info(self) -> dict:
        return {
            "provider": self.active_provider,
            "provider_label": self.provider_label,
            "model": "mock-rule-based" if self.is_mock else self.llm_model,
            "mock": self.is_mock,
            "mock_reason": (
                "未配置 LLM_API_KEY，已自动降级为离线演示模式"
                if self.is_mock and self.llm_provider != "mock"
                else None
            ),
            "dense_embeddings": self.dense_embeddings_enabled,
            "env": self.app_env,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
