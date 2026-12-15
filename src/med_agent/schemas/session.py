"""会话管理数据结构。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SessionStatus = Literal["active", "waiting_review", "completed", "rejected", "expired"]
SessionKind = Literal["emr", "qa"]
MessageRole = Literal["doctor", "assistant", "system"]


class Session(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session_id: str
    tenant_id: str = "default"
    patient_id: str | None = None
    kind: SessionKind
    owner: str
    title: str | None = None
    status: SessionStatus = "active"
    case_id: str
    review_item_id: str | None = None
    version: int = 1
    created_at: str
    updated_at: str
    expires_at: str
    deleted_at: str | None = None


class SessionMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    message_id: str
    session_id: str
    turn_index: int
    role: MessageRole
    content: dict[str, Any] = Field(default_factory=dict)
    state_ref: dict[str, Any] | None = None
    created_at: str


class SessionCreateRequest(BaseModel):
    kind: SessionKind = "emr"
    patient_id: str | None = Field(default=None, max_length=64)
    title: str | None = Field(default=None, max_length=120)


class SessionUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)
    version: int | None = Field(default=None, ge=1)


class DialogueFragmentRequest(BaseModel):
    dialogue: str = Field(..., min_length=1)


class SessionGenerateRequest(BaseModel):
    dialogue: str | None = Field(default=None, max_length=50_000)
    version: int | None = Field(default=None, ge=1)


class SessionReextractRequest(BaseModel):
    fields: list[str] = Field(default_factory=list, max_length=20)
    version: int | None = Field(default=None, ge=1)
