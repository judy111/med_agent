"""FastAPI 服务入口。"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from contextlib import asynccontextmanager, suppress
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..alerts import evaluate_memory_alerts, evaluate_session_alerts
from ..config import get_settings
from ..export import markdown_to_docx
from ..graph.emr_graph import get_emr_graph, resume_emr_graph
from ..llm import LLMUnavailableError
from ..memory import get_memory_store
from ..metrics import (
    HTTP_REQUEST_LATENCY_MS,
    HTTP_REQUESTS_TOTAL,
    MEMORY_CONFLICTS_TOTAL,
    METRICS,
    SESSION_RESUME_LATENCY_MS,
    SESSION_RESUME_TOTAL,
    escape_label_value,
)
from ..rag.graph import get_rag_graph
from ..rag.retriever import get_retriever
from ..review import ReviewQueueConflict, get_review_queue
from ..review_edits import ReviewEditError, apply_field_updates
from ..schemas.emr import EMRExtraction
from ..schemas.review import ReviewFieldUpdate, ReviewItem
from ..schemas.session import (
    DialogueFragmentRequest,
    Session,
    SessionCreateRequest,
    SessionGenerateRequest,
    SessionMessage,
    SessionReextractRequest,
    SessionStatus,
    SessionUpdateRequest,
)
from ..security import (
    Principal,
    actor_for,
    require_role,
    validate_rbac_settings,
)
from ..sessions import (
    SessionConflict,
    SessionNotFound,
    SessionService,
    get_session_service,
)
from ..templates import render_emr

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLE_QUESTIONS = [
    "一般高血压患者的降压目标是多少？",
    "稳定性冠心病患者需要长期服用阿司匹林吗？剂量是多少？",
    "超高危患者的 LDL-C 目标值是多少？",
    "他汀治疗后 LDL-C 不达标，下一步怎么办？",
    "心力衰竭患者的血压目标是多少？",
]

ViewerPrincipal = Annotated[Principal, Depends(require_role("viewer"))]
DoctorPrincipal = Annotated[Principal, Depends(require_role("doctor"))]
AdminPrincipal = Annotated[Principal, Depends(require_role("admin"))]


class EMRGenerateRequest(BaseModel):
    dialogue: str = Field(..., min_length=1, description="粘贴的医患对话文本")
    patient_id: str | None = Field(
        default=None,
        max_length=64,
        description="患者 scope ID，用于记忆隔离；不传则不召回/写回记忆",
    )
    session_id: str | None = Field(
        default=None, max_length=64, description="可选会话 ID；不传则新建会话"
    )
    version: int | None = Field(
        default=None, ge=1, description="可选乐观锁版本；会话并发写入时校验"
    )


class EMRGenerateResponse(BaseModel):
    thread_id: str
    session_id: str = ""
    session_status: str = ""
    extraction: dict[str, Any]
    record_markdown: str
    validation: dict[str, Any]
    trace: list[dict[str, Any]]
    mode: dict[str, Any]
    branch: str | None = None
    finalized: bool = False
    human_review_required: bool = False
    review_reason: str | None = None
    review_item_id: str | None = None
    term_mappings: list[dict[str, Any]] = Field(default_factory=list)
    drug_interaction_findings: list[dict[str, Any]] = Field(default_factory=list)
    tool_events: list[dict[str, Any]] = Field(default_factory=list)
    memory_recalled: dict[str, Any] | None = None
    memory_write: dict[str, Any] | None = None
    confidence: dict[str, float] = Field(default_factory=dict)
    prompt_version: str | None = None
    model_label: str | None = None


class ReviewUpdateRequest(BaseModel):
    record_markdown: str | None = Field(default=None, max_length=100_000)
    field_updates: list[ReviewFieldUpdate] = Field(default_factory=list, max_length=100)
    note: str = Field(default="", max_length=500)


class ReviewResolveRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    record_markdown: str | None = Field(default=None, max_length=100_000)
    field_updates: list[ReviewFieldUpdate] = Field(default_factory=list, max_length=100)
    note: str = Field(default="", max_length=500)


class MemoryConflictResolveRequest(BaseModel):
    decision: Literal["approved", "rejected"]
    actor: str = Field(default="doctor", max_length=64)


class EMRExportRequest(BaseModel):
    record_markdown: str = Field(..., min_length=1)
    filename: str = "emr_draft.docx"


class RAGQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=6, ge=1, le=10)
    latest_only: bool = Field(default=True, description="仅检索各指南家族的最新版本")
    patient_id: str | None = Field(
        default=None,
        max_length=64,
        description="可选患者 scope；用于把历史诊断/过敏/用药作为适用性背景",
    )
    session_id: str | None = Field(
        default=None, max_length=64, description="可选指南问答会话 ID（多轮追问）"
    )


class RAGQueryResponse(BaseModel):
    query: str
    session_id: str | None = None
    patient_id: str | None = None
    patient_context: str | None = None
    rewritten_query: str | None
    answer: str
    insufficient_evidence: bool
    citations: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    trace: list[dict[str, Any]]
    mode: dict[str, Any]
    latest_only: bool = True
    retrieval_confidence: float = 0.0
    low_retrieval_confidence: bool = False
    retrieval_method: str = "bm25"


def _setup_logging() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


async def _session_cleanup_loop() -> None:
    settings = get_settings()
    interval = max(5, settings.session_cleanup_interval_seconds)
    while True:
        await asyncio.sleep(interval)
        try:
            get_session_service().cleanup_expired()
        except Exception:  # noqa: BLE001 - 后台清理失败不应终止服务
            logger.warning("会话过期清理失败")


@asynccontextmanager
async def lifespan(_: FastAPI):
    _setup_logging()
    settings = get_settings()
    validate_rbac_settings(settings)
    logger.info("启动心内科 Agent，模型模式：%s", settings.public_info())
    # 预热，避免首个请求承担建图和 BM25 初始化耗时。
    get_emr_graph()
    get_rag_graph()
    retriever = get_retriever()
    logger.info("指南语料：%s", retriever.stats())
    cleanup_task = None
    if settings.session_enabled:
        cleanup_task = asyncio.create_task(_session_cleanup_loop())
    try:
        yield
    finally:
        if cleanup_task is not None:
            cleanup_task.cancel()
            with suppress(asyncio.CancelledError):
                await cleanup_task


app = FastAPI(
    title="心血管内科 AI 病历助手",
    version="0.1.0",
    description="LangGraph + DeepSeek/内网模型的 EMR 生成与指南 RAG 演示。",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _route_label(request) -> str:
    """用路由模板而非真实路径作为标签，避免患者 ID 进入指标。"""
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


@app.middleware("http")
async def collect_http_metrics(request, call_next):
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        HTTP_REQUESTS_TOTAL.inc(
            {
                "method": request.method,
                "route": _route_label(request),
                "status": "500",
            }
        )
        HTTP_REQUEST_LATENCY_MS.observe(
            (time.perf_counter() - started) * 1000,
            {"method": request.method, "route": _route_label(request)},
        )
        raise
    labels = {"method": request.method, "route": _route_label(request)}
    HTTP_REQUESTS_TOTAL.inc({**labels, "status": str(response.status_code)})
    HTTP_REQUEST_LATENCY_MS.observe((time.perf_counter() - started) * 1000, labels)
    return response


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    settings = get_settings()
    pending = sum(1 for item in get_review_queue().list(limit=1000) if item.status == "pending")
    shadow = getattr(get_memory_store(), "shadow_stats", None)
    return {
        "status": "ok",
        "llm": settings.public_info(),
        "guidelines": get_retriever().stats(),
        "memory_enabled": settings.memory_enabled,
        "memory_backend": settings.memory_backend,
        "memory_shadow": shadow.snapshot() if shadow is not None else None,
        "max_reextract_rounds": settings.max_reextract_rounds,
        "review_queue_pending": pending,
        "session_backend": settings.session_backend,
        "session_stats": (
            get_session_service().stats() if settings.session_enabled else None
        ),
        "disclaimer": "AI 辅助工具，输出须经医生审核，不构成诊断或处方。",
    }


@app.get("/api/samples/dialogue")
def sample_dialogue():
    settings = get_settings()
    return {"dialogue": settings.sample_dialogue_path.read_text(encoding="utf-8")}


@app.get("/api/samples/questions")
def sample_questions():
    return {"questions": SAMPLE_QUESTIONS}


@app.get("/api/guidelines")
def guidelines():
    retriever = get_retriever()
    return {
        "stats": retriever.stats(),
        "questions": SAMPLE_QUESTIONS,
    }


def _require_session(service: SessionService, session_id: str) -> Session:
    session = service.get(session_id)
    if session is None or session.deleted_at is not None:
        raise HTTPException(status_code=404, detail="会话不存在")
    if session.status == "expired":
        raise HTTPException(status_code=410, detail="会话已过期")
    return session


def _authorize_session(session: Session, principal: Principal) -> None:
    if principal.role == "admin":
        return
    if session.owner != actor_for(principal):
        raise HTTPException(status_code=403, detail="无权访问该会话")


def _state_summary(session: Session, messages: list[SessionMessage]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for message in reversed(messages):
        if message.state_ref:
            summary = dict(message.state_ref)
            break
    summary["status"] = session.status
    summary["review_item_id"] = session.review_item_id
    return summary


def _build_generate_response(
    result: dict[str, Any],
    *,
    thread_id: str,
    session_id: str,
    session_status: str,
    settings,
) -> EMRGenerateResponse:
    validation = result["validation"]
    validation_payload = validation.model_dump(mode="json")
    validation_payload["summary"] = validation.counts()
    extraction = result["extraction"]
    return EMRGenerateResponse(
        thread_id=thread_id,
        session_id=session_id,
        session_status=session_status,
        extraction=extraction.model_dump(mode="json"),
        record_markdown=result["record_markdown"],
        validation=validation_payload,
        trace=result.get("trace", []),
        mode=settings.public_info(),
        branch=result.get("branch"),
        finalized=bool(result.get("finalized")),
        human_review_required=bool(result.get("human_review_required")),
        review_reason=result.get("review_reason"),
        review_item_id=result.get("review_item_id"),
        term_mappings=result.get("term_mappings", []),
        drug_interaction_findings=result.get("drug_interaction_findings", []),
        tool_events=result.get("tool_events", []),
        memory_recalled=(
            result["memory"].model_dump(mode="json") if result.get("memory") else None
        ),
        memory_write=result.get("memory_write"),
        confidence=extraction.confidence,
        prompt_version=result.get("prompt_version"),
        model_label=result.get("model_label"),
    )


def _run_emr_generation(
    session: Session,
    dialogue: str,
    *,
    service: SessionService,
    principal: Principal,
    expected_version: int,
    settings,
) -> EMRGenerateResponse:
    try:
        working = service.extend_idle(
            session.session_id, expected_version=expected_version
        )
    except SessionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    service.append_message(
        session.session_id,
        role="doctor",
        content={"type": "dialogue", "dialogue": dialogue},
    )
    try:
        result = get_emr_graph().invoke(
            {
                "dialogue_raw": dialogue,
                "patient_id": session.patient_id,
                "case_id": session.case_id,
            },
            config={"configurable": {"thread_id": session.session_id}},
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        # 不记录对话正文，避免 PHI 进入日志。
        logger.exception("病历生成失败")
        raise HTTPException(
            status_code=502,
            detail="病历生成失败，请检查模型服务配置后重试。",
        ) from exc

    validation = result["validation"]
    extraction = result["extraction"]
    waiting = bool(result.get("human_review_required")) or "__interrupt__" in result
    try:
        if waiting:
            updated = service.mark_waiting_review(
                session.session_id,
                expected_version=working.version,
                review_item_id=result.get("review_item_id"),
            )
        elif result.get("finalized"):
            updated = service.mark_finished(
                session.session_id,
                expected_version=working.version,
                status="completed",
            )
        else:
            final_status = (
                "rejected"
                if result.get("review_decision") == "rejected"
                else "completed"
            )
            updated = service.mark_finished(
                session.session_id,
                expected_version=working.version,
                status=final_status,
            )
    except SessionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    service.append_message(
        session.session_id,
        role="assistant",
        content={
            "type": "emr_result",
            "branch": result.get("branch"),
            "finalized": bool(result.get("finalized")),
            "human_review_required": bool(result.get("human_review_required")),
            "review_item_id": result.get("review_item_id"),
            "record_markdown": result.get("record_markdown") or "",
        },
        state_ref={
            "extraction": extraction.model_dump(mode="json"),
            "validation_summary": validation.counts(),
            "review_reason": result.get("review_reason"),
        },
    )
    return _build_generate_response(
        result,
        thread_id=session.session_id,
        session_id=session.session_id,
        session_status=updated.status,
        settings=settings,
    )


def _reconcile_waiting_sessions(
    service: SessionService, *, owner: str | None = None, limit: int = 20
) -> None:
    """补偿：复核已处理但会话仍在 waiting_review 时尝试恢复。"""
    queue = get_review_queue()
    waiting = service.list(status="waiting_review", owner=owner, limit=limit)
    for session in waiting:
        if not session.review_item_id or session.kind != "emr":
            continue
        item = queue.get(session.review_item_id)
        if item is None or item.status not in {"approved", "rejected"}:
            continue
        try:
            graph = get_emr_graph()
            snapshot = graph.get_state(
                {"configurable": {"thread_id": session.session_id}}
            )
            if snapshot is None or not getattr(snapshot, "interrupts", None):
                continue
            resume_started = time.perf_counter()
            result = resume_emr_graph(
                session.session_id, decision=item.status, actor="system"
            )
            SESSION_RESUME_TOTAL.inc({"outcome": "ok"})
            SESSION_RESUME_LATENCY_MS.observe(
                (time.perf_counter() - resume_started) * 1000
            )
            status = "completed" if result.get("finalized") else "rejected"
            service.mark_finished(
                session.session_id,
                expected_version=session.version,
                status=status,
            )
            service.append_message(
                session.session_id,
                role="assistant",
                content={
                    "type": "emr_result",
                    "branch": result.get("branch"),
                    "finalized": bool(result.get("finalized")),
                    "human_review_required": False,
                    "review_item_id": session.review_item_id,
                    "record_markdown": result.get("record_markdown") or "",
                },
                state_ref={
                    "extraction": (
                        result["extraction"].model_dump(mode="json")
                        if result.get("extraction") is not None
                        else None
                    ),
                    "validation_summary": (
                        result["validation"].counts()
                        if result.get("validation") is not None
                        else None
                    ),
                    "review_decision": item.status,
                },
            )
        except Exception:  # noqa: BLE001 - 补偿失败保留 waiting_review 待下次重试
            logger.warning("补偿恢复会话失败")


@app.post("/api/emr/generate", response_model=EMRGenerateResponse)
def generate_emr(
    request: EMRGenerateRequest,
    principal: DoctorPrincipal,
):
    settings = get_settings()
    if len(request.dialogue) > settings.max_dialogue_chars:
        raise HTTPException(
            status_code=413,
            detail=f"对话过长（{len(request.dialogue)} 字符），请拆分为不超过 "
            f"{settings.max_dialogue_chars} 字符的片段。",
        )
    if not settings.session_enabled:
        if request.session_id:
            raise HTTPException(status_code=409, detail="会话功能未启用")
        thread_id = uuid4().hex
        try:
            result = get_emr_graph().invoke(
                {
                    "dialogue_raw": request.dialogue,
                    "patient_id": request.patient_id,
                    "case_id": thread_id,
                },
                config={"configurable": {"thread_id": thread_id}},
            )
        except LLMUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("病历生成失败")
            raise HTTPException(
                status_code=502,
                detail="病历生成失败，请检查模型服务配置后重试。",
            ) from exc
        return _build_generate_response(
            result,
            thread_id=thread_id,
            session_id="",
            session_status="",
            settings=settings,
        )
    service = get_session_service()
    actor = actor_for(principal)
    if request.session_id:
        session = _require_session(service, request.session_id)
        _authorize_session(session, principal)
        if session.kind != "emr":
            raise HTTPException(status_code=422, detail="该会话不是病历会话")
        if request.patient_id is not None and request.patient_id != session.patient_id:
            raise HTTPException(status_code=409, detail="会话已绑定其他患者")
        if session.status != "active":
            raise HTTPException(status_code=409, detail="会话当前状态不可生成")
        if request.version is not None and request.version != session.version:
            raise HTTPException(status_code=409, detail="会话版本冲突，请刷新后重试")
        expected_version = session.version
    else:
        session = service.create(
            kind="emr",
            patient_id=request.patient_id,
            owner=actor,
        )
        expected_version = session.version
    return _run_emr_generation(
        session,
        request.dialogue,
        service=service,
        principal=principal,
        expected_version=expected_version,
        settings=settings,
    )


@app.post("/api/sessions")
def create_session(
    request: SessionCreateRequest,
    principal: DoctorPrincipal,
):
    if not get_settings().session_enabled:
        raise HTTPException(status_code=409, detail="会话功能未启用")
    service = get_session_service()
    session = service.create(
        kind=request.kind,
        patient_id=request.patient_id,
        owner=actor_for(principal),
        title=request.title,
    )
    return {"session": session.model_dump(mode="json")}


@app.get("/api/sessions")
def list_sessions(
    principal: ViewerPrincipal,
    patient_id: str | None = None,
    status: SessionStatus | None = None,
    limit: int = 50,
):
    if not get_settings().session_enabled:
        return {"items": []}
    service = get_session_service()
    owner = None if principal.role == "admin" else actor_for(principal)
    if status in {None, "waiting_review"}:
        try:
            _reconcile_waiting_sessions(service, owner=owner)
        except Exception:  # noqa: BLE001 - 补偿失败不应阻断列表
            logger.warning("等待复核会话补偿失败")
    items = service.list(
        patient_id=patient_id,
        status=status,
        owner=owner,
        limit=min(max(limit, 1), 200),
    )
    return {"items": [item.model_dump(mode="json") for item in items]}


@app.get("/api/sessions/alerts")
def session_alerts(
    _principal: AdminPrincipal,
):
    settings = get_settings()
    alerts = (
        evaluate_session_alerts(get_session_service(), settings)
        if settings.session_enabled
        else []
    )
    return {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "alerts": [alert.as_dict() for alert in alerts],
    }


@app.get("/api/sessions/{session_id}")
def get_session(
    session_id: str,
    principal: ViewerPrincipal,
):
    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    messages = service.list_messages(session_id)
    return {
        "session": session.model_dump(mode="json"),
        "messages": [message.model_dump(mode="json") for message in messages],
        "state_summary": _state_summary(session, messages),
    }


@app.patch("/api/sessions/{session_id}")
def update_session(
    session_id: str,
    request: SessionUpdateRequest,
    principal: DoctorPrincipal,
):
    if request.title is None:
        raise HTTPException(status_code=422, detail="没有需要保存的修改")
    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    if request.version is not None and request.version != session.version:
        raise HTTPException(status_code=409, detail="会话版本冲突，请刷新后重试")
    try:
        updated = service.update(
            session_id,
            expected_version=session.version,
            title=request.title,
        )
    except SessionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except SessionNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"session": updated.model_dump(mode="json")}


@app.delete("/api/sessions/{session_id}")
def delete_session(
    session_id: str,
    principal: DoctorPrincipal,
):
    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    if not service.delete(session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted": True, "session_id": session_id}


@app.post("/api/sessions/{session_id}/dialogue")
def append_session_dialogue(
    session_id: str,
    request: DialogueFragmentRequest,
    principal: DoctorPrincipal,
):
    settings = get_settings()
    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    if session.kind != "emr":
        raise HTTPException(status_code=422, detail="该会话不是病历会话")
    if session.status != "active":
        raise HTTPException(status_code=409, detail="会话当前状态不可追加对话")
    messages = service.list_messages(session_id, limit=None)
    existing = [
        str(message.content.get("text") or "")
        for message in messages
        if message.content.get("type") == "dialogue_fragment"
    ]
    total = sum(len(item) for item in existing) + len(request.dialogue)
    if total > settings.max_dialogue_chars:
        raise HTTPException(
            status_code=413,
            detail=f"累计对话过长（{total} 字符），超过上限 "
            f"{settings.max_dialogue_chars} 字符。",
        )
    service.append_message(
        session_id,
        role="doctor",
        content={"type": "dialogue_fragment", "text": request.dialogue},
        state_ref={"fragment_chars": len(request.dialogue), "total_chars": total},
    )
    refreshed = service.get(session_id) or session
    return {
        "session": refreshed.model_dump(mode="json"),
        "fragment_chars": len(request.dialogue),
        "total_chars": total,
    }


@app.post("/api/sessions/{session_id}/generate", response_model=EMRGenerateResponse)
def generate_session_emr(
    session_id: str,
    principal: DoctorPrincipal,
    request: SessionGenerateRequest | None = None,
):
    settings = get_settings()
    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    if session.kind != "emr":
        raise HTTPException(status_code=422, detail="该会话不是病历会话")
    if session.status != "active":
        raise HTTPException(status_code=409, detail="会话当前状态不可生成")
    if (
        request is not None
        and request.version is not None
        and request.version != session.version
    ):
        raise HTTPException(status_code=409, detail="会话版本冲突，请刷新后重试")
    dialogue = None
    if request is not None and request.dialogue:
        dialogue = request.dialogue
    else:
        messages = service.list_messages(session_id, limit=None)
        fragments = [
            str(message.content.get("text") or "")
            for message in messages
            if message.content.get("type") == "dialogue_fragment"
        ]
        if fragments:
            dialogue = "\n".join(fragments)
    if not dialogue:
        raise HTTPException(status_code=422, detail="会话没有对话片段或对话内容")
    if len(dialogue) > settings.max_dialogue_chars:
        raise HTTPException(status_code=413, detail="对话超过长度上限。")
    return _run_emr_generation(
        session,
        dialogue,
        service=service,
        principal=principal,
        expected_version=session.version,
        settings=settings,
    )


@app.post("/api/sessions/{session_id}/reextract")
def reextract_session(
    session_id: str,
    request: SessionReextractRequest,
    principal: DoctorPrincipal,
):
    from ..agents.coordinators import ResolutionCoordinator
    from ..graph.emr_graph import _build_deps

    service = get_session_service()
    session = _require_session(service, session_id)
    _authorize_session(session, principal)
    if session.kind != "emr":
        raise HTTPException(status_code=422, detail="该会话不是病历会话")
    if session.status not in {"active", "completed"}:
        raise HTTPException(status_code=409, detail="会话当前状态不可重抽")
    if request.version is not None and request.version != session.version:
        raise HTTPException(status_code=409, detail="会话版本冲突，请刷新后重试")
    graph = get_emr_graph()
    config = {"configurable": {"thread_id": session.session_id}}
    try:
        snapshot = graph.get_state(config)
        state_values = dict(snapshot.values) if snapshot is not None else {}
    except Exception:  # noqa: BLE001
        state_values = {}
    if not all(
        state_values.get(key)
        for key in ("dialogue", "extraction", "validation")
    ):
        raise HTTPException(status_code=409, detail="会话没有可重抽的流程状态")
    if not request.fields and not any(
        diff.suggested_action == "re_extract"
        for diff in state_values["validation"].diffs
    ):
        raise HTTPException(status_code=422, detail="当前没有可重抽的字段")
    try:
        patch = ResolutionCoordinator(_build_deps()).run(
            state_values, fields=request.fields or None
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("会话定向重抽失败")
        raise HTTPException(status_code=502, detail="定向重抽失败，请稍后重试。") from exc
    extraction = patch.get("extraction") or state_values["extraction"]
    changed = not bool(patch.get("reextract_failed", True))
    record_markdown = render_emr(extraction)
    patch_state = {
        "extraction": extraction,
        "record_markdown": record_markdown,
        "reextract_failed": bool(patch.get("reextract_failed", False)),
        "reextract_fields": patch.get("reextract_fields", []),
        "reextract_context_info": patch.get("reextract_context_info", []),
        "trace": patch.get("trace", []),
    }
    if "reextract_round" in patch:
        patch_state["reextract_round"] = patch["reextract_round"]
    try:
        graph.update_state(config, patch_state)
    except Exception:  # noqa: BLE001 - checkpoint 更新失败不影响本次返回
        logger.warning("重抽结果写回 checkpoint 失败")
    service.append_message(
        session.session_id,
        role="assistant",
        content={
            "type": "emr_reextract",
            "branch": state_values.get("branch"),
            "finalized": bool(state_values.get("finalized")),
            "record_markdown": record_markdown,
        },
        state_ref={
            "extraction": extraction.model_dump(mode="json"),
            "reextract_fields": patch.get("reextract_fields", []),
            "reextract_failed": bool(patch.get("reextract_failed", False)),
        },
    )
    refreshed = service.get(session.session_id) or session
    return {
        "session": refreshed.model_dump(mode="json"),
        "extraction": extraction.model_dump(mode="json"),
        "record_markdown": record_markdown,
        "changed": changed,
        "reextract_fields": patch.get("reextract_fields", []),
        "trace": patch.get("trace", []),
    }


@app.post("/api/emr/export")
def export_emr(
    request: EMRExportRequest,
    _principal: ViewerPrincipal,
):
    if len(request.record_markdown) > 100_000:
        raise HTTPException(status_code=413, detail="病历文本过长。")
    buffer = markdown_to_docx(request.record_markdown)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", request.filename or "emr_draft.docx")
    if not safe_name.lower().endswith(".docx"):
        safe_name += ".docx"
    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
    )


def _apply_review_update(
    queue: Any,
    item: ReviewItem,
    request: ReviewUpdateRequest | ReviewResolveRequest,
    *,
    actor: str,
) -> ReviewItem:
    has_updates = bool(request.field_updates)
    has_markdown = request.record_markdown is not None
    if not has_updates and not has_markdown:
        raise HTTPException(status_code=422, detail="没有需要保存的修改")

    changes = []
    extraction_payload = None
    markdown = request.record_markdown
    if has_updates:
        try:
            current = EMRExtraction.model_validate(item.extraction)
            reviewed, changes = apply_field_updates(current, request.field_updates)
        except ReviewEditError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=422, detail=f"当前抽取结构无法修改：{exc}"
            ) from exc
        extraction_payload = reviewed.model_dump(mode="json")
        if markdown is None:
            markdown = render_emr(reviewed)

    updated = queue.update(
        item.item_id,
        extraction=extraction_payload,
        record_markdown=markdown,
        actor=actor,
        note=request.note,
        changes=changes,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="复核队列条目不存在")
    return updated


@app.get("/api/review/queue")
def review_queue(
    _principal: ViewerPrincipal,
    limit: int = 50,
):
    items = [item.model_dump(mode="json") for item in get_review_queue().list(limit=limit)]
    return {"items": items, "pending": sum(1 for item in items if item["status"] == "pending")}


@app.patch("/api/review/{item_id}")
def update_review(
    item_id: str,
    request: ReviewUpdateRequest,
    principal: DoctorPrincipal,
):
    queue = get_review_queue()
    item = queue.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="复核队列条目不存在")
    if item.status != "pending":
        raise HTTPException(status_code=409, detail="该复核条目已处理，不能再修改")
    try:
        updated = _apply_review_update(
            queue, item, request, actor=actor_for(principal)
        )
    except ReviewQueueConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"item": updated.model_dump(mode="json")}


@app.post("/api/review/{item_id}/resolve")
def resolve_review(
    item_id: str,
    request: ReviewResolveRequest,
    principal: DoctorPrincipal,
):
    queue = get_review_queue()
    item = queue.get(item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="复核队列条目不存在")
    if item.status != "pending":
        raise HTTPException(status_code=409, detail="该复核条目已处理")
    actor = actor_for(principal)
    try:
        if request.field_updates or request.record_markdown is not None:
            item = _apply_review_update(queue, item, request, actor=actor)
        item = queue.resolve(
            item_id, request.decision, actor=actor, note=request.note
        )
    except ReviewQueueConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if item is None:
        raise HTTPException(status_code=404, detail="复核队列条目不存在")
    memory_result = None
    resume_error = None
    session: Session | None = None
    updated_session: Session | None = None
    service = get_session_service() if get_settings().session_enabled else None
    if service is not None and item.case_id:
        try:
            session = service.get_by_review_item(item.item_id) or service.get_by_case_id(
                item.case_id
            )
        except Exception:  # noqa: BLE001 - 读取会话失败不影响复核落库
            logger.warning("读取复核关联会话失败")
            session = None
    resumed = False
    if session is not None and session.kind == "emr" and session.status == "waiting_review":
        try:
            resume_started = time.perf_counter()
            result = resume_emr_graph(
                session.session_id, decision=item.status, actor=actor
            )
            SESSION_RESUME_TOTAL.inc({"outcome": "ok"})
            SESSION_RESUME_LATENCY_MS.observe(
                (time.perf_counter() - resume_started) * 1000
            )
            resumed = True
            final_status = "completed" if result.get("finalized") else "rejected"
            session_now = service.get(session.session_id) or session
            try:
                updated_session = service.mark_finished(
                    session.session_id,
                    expected_version=session_now.version,
                    status=final_status,
                )
            except SessionConflict:
                session_now = service.get(session.session_id) or session_now
                updated_session = service.mark_finished(
                    session.session_id,
                    expected_version=session_now.version,
                    status=final_status,
                )
            memory_result = result.get("memory_write")
            conflicts = (memory_result or {}).get("conflicts") or []
            if conflicts:
                MEMORY_CONFLICTS_TOTAL.inc({"action": "created"}, len(conflicts))
            extraction = result.get("extraction")
            validation = result.get("validation")
            service.append_message(
                session.session_id,
                role="assistant",
                content={
                    "type": "emr_result",
                    "branch": result.get("branch"),
                    "finalized": bool(result.get("finalized")),
                    "human_review_required": False,
                    "review_item_id": item.item_id,
                    "record_markdown": result.get("record_markdown") or "",
                },
                state_ref={
                    "extraction": (
                        extraction.model_dump(mode="json") if extraction is not None else None
                    ),
                    "validation_summary": (
                        validation.counts() if validation is not None else None
                    ),
                    "review_decision": item.status,
                },
            )
        except Exception:  # 复核已落库，保留 waiting_review 待补偿
            SESSION_RESUME_TOTAL.inc({"outcome": "error"})
            logger.exception("复核后恢复会话失败")
            resume_error = "会话恢复失败，可稍后重试"
    if (
        not resumed
        and (session is None or session.status != "waiting_review")
        and item.status == "approved"
        and item.patient_scope
        and item.extraction
    ):
        memory_result = get_memory_store().write_from_dict(
            item.patient_scope,
            item.extraction,
            item.case_id,
            actor=actor,
            source_type="doctor_approved",
        ).model_dump(mode="json")
        conflicts = memory_result.get("conflicts") or []
        if conflicts:
            MEMORY_CONFLICTS_TOTAL.inc({"action": "created"}, len(conflicts))
    response_session = updated_session or session
    return {
        "item": item.model_dump(mode="json"),
        "memory_write": memory_result,
        "session": (
            response_session.model_dump(mode="json")
            if response_session is not None
            else None
        ),
        "resume_error": resume_error,
    }


@app.get("/api/memory/conflicts")
def list_memory_conflicts(
    patient_id: str,
    _principal: ViewerPrincipal,
    status: Literal["pending", "approved", "rejected"] = "pending",
):
    store = get_memory_store()
    lister = getattr(store, "list_conflicts", None)
    conflicts = lister(patient_id, status=status) if lister is not None else []
    return {
        "patient_id": patient_id,
        "status": status,
        "conflicts": [item.model_dump(mode="json") for item in conflicts],
    }


@app.get("/api/memory/stats")
def memory_stats(
    _principal: ViewerPrincipal,
    patient_id: str | None = None,
):
    store = get_memory_store()
    stats = getattr(store, "stats", None)
    return {
        "backend": get_settings().memory_backend,
        "scope_id": patient_id,
        "stats": stats(patient_id) if stats is not None else None,
    }


@app.post("/api/memory/conflicts/{conflict_id}/resolve")
def resolve_memory_conflict(
    conflict_id: str,
    request: MemoryConflictResolveRequest,
    principal: DoctorPrincipal,
):
    store = get_memory_store()
    resolver = getattr(store, "resolve_conflict", None)
    if resolver is None:
        raise HTTPException(status_code=400, detail="当前记忆后端不支持冲突裁决")
    conflict = resolver(
        conflict_id,
        decision=request.decision,
        actor=actor_for(principal, request.actor),
    )
    if conflict is None:
        raise HTTPException(status_code=404, detail="记忆冲突不存在")
    MEMORY_CONFLICTS_TOTAL.inc({"action": request.decision})
    return {"conflict": conflict.model_dump(mode="json")}


@app.get("/api/memory/alerts")
def memory_alerts(
    _principal: AdminPrincipal,
):
    alerts = evaluate_memory_alerts(get_memory_store(), get_settings())
    return {
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "alerts": [alert.as_dict() for alert in alerts],
    }


def _memory_stats_prometheus(store) -> str:
    stats_fn = getattr(store, "stats", None)
    if stats_fn is None:
        return ""
    try:
        stats = stats_fn(None) or {}
    except Exception:  # noqa: BLE001 - 指标采集失败不应影响抓取
        return (
            "# HELP med_agent_memory_stats_error 记忆统计采集失败\n"
            "# TYPE med_agent_memory_stats_error gauge\n"
            "med_agent_memory_stats_error 1\n"
        )
    lines = [
        "# HELP med_agent_memory_items 记忆条目数（按类别和状态）",
        "# TYPE med_agent_memory_items gauge",
    ]
    for category, statuses in sorted((stats.get("items") or {}).items()):
        for status, count in sorted(statuses.items()):
            lines.append(
                "med_agent_memory_items"
                f'{{category="{escape_label_value(category)}",'
                f'status="{escape_label_value(status)}"}} {int(count)}'
            )
    lines.extend(
        [
            "# HELP med_agent_memory_conflicts 记忆冲突数（按状态）",
            "# TYPE med_agent_memory_conflicts gauge",
        ]
    )
    for status, count in sorted((stats.get("conflicts") or {}).items()):
        lines.append(
            "med_agent_memory_conflicts"
            f'{{status="{escape_label_value(status)}"}} {int(count)}'
        )
    lines.extend(
        [
            "# HELP med_agent_memory_cases 记忆 case 数",
            "# TYPE med_agent_memory_cases gauge",
            f"med_agent_memory_cases {int(stats.get('cases') or 0)}",
            "# HELP med_agent_memory_access_log 记忆访问审计条数",
            "# TYPE med_agent_memory_access_log gauge",
            f"med_agent_memory_access_log {int(stats.get('access_log') or 0)}",
            "# HELP med_agent_memory_cache 召回缓存统计",
            "# TYPE med_agent_memory_cache gauge",
        ]
    )
    cache = stats.get("cache") or {}
    for field in ("hits", "misses", "evictions", "entries"):
        lines.append(
            f'med_agent_memory_cache{{field="{field}"}} {int(cache.get(field) or 0)}'
        )
    return "\n".join(lines) + "\n"


def _session_stats_prometheus() -> str:
    settings = get_settings()
    if not settings.session_enabled:
        return ""
    try:
        stats = get_session_service().stats() or {}
    except Exception:  # noqa: BLE001 - 指标采集失败不应影响抓取
        return (
            "# HELP med_agent_sessions_stats_error 会话统计采集失败\n"
            "# TYPE med_agent_sessions_stats_error gauge\n"
            "med_agent_sessions_stats_error 1\n"
        )
    lines = [
        "# HELP med_agent_sessions 会话数（按状态）",
        "# TYPE med_agent_sessions gauge",
    ]
    for status, count in sorted((stats.get("by_status") or {}).items()):
        lines.append(
            f'med_agent_sessions{{status="{escape_label_value(status)}"}} {int(count)}'
        )
    lines.extend(
        [
            "# HELP med_agent_session_messages 会话消息数",
            "# TYPE med_agent_session_messages gauge",
            f"med_agent_session_messages {int(stats.get('messages') or 0)}",
        ]
    )
    return "\n".join(lines) + "\n"


def _alerts_prometheus(store) -> str:
    alerts = evaluate_memory_alerts(store, get_settings())
    counts = {"warning": 0, "critical": 0}
    for alert in alerts:
        counts[alert.severity] += 1
    return (
        "# HELP med_agent_memory_alerts_active 当前触发的记忆告警数\n"
        "# TYPE med_agent_memory_alerts_active gauge\n"
        f'med_agent_memory_alerts_active{{severity="warning"}} {counts["warning"]}\n'
        f'med_agent_memory_alerts_active{{severity="critical"}} {counts["critical"]}\n'
    )


@app.get("/api/metrics", include_in_schema=False)
def prometheus_metrics(
    _principal: AdminPrincipal,
):
    store = get_memory_store()
    body = METRICS.render_prometheus()
    body += _memory_stats_prometheus(store)
    body += _session_stats_prometheus()
    body += _alerts_prometheus(store)
    return PlainTextResponse(
        body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/api/guidelines/query", response_model=RAGQueryResponse)
def query_guidelines(
    request: RAGQueryRequest,
    principal: ViewerPrincipal,
):
    settings = get_settings()
    service = get_session_service() if settings.session_enabled else None
    session: Session | None = None
    history_context = ""
    patient_id = request.patient_id
    if request.session_id:
        if service is None:
            raise HTTPException(status_code=409, detail="会话功能未启用")
        session = _require_session(service, request.session_id)
        _authorize_session(session, principal)
        if session.kind != "qa":
            raise HTTPException(status_code=422, detail="该会话不是指南问答会话")
        if session.status != "active":
            raise HTTPException(status_code=409, detail="会话当前状态不可继续问答")
        if request.patient_id is not None and request.patient_id != session.patient_id:
            raise HTTPException(status_code=409, detail="会话已绑定其他患者")
        if session.patient_id is not None:
            patient_id = session.patient_id
        history_context = service.build_history_context(session.session_id)
        try:
            service.extend_idle(
                session.session_id, expected_version=session.version
            )
        except SessionConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except SessionNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    patient_context = ""
    if patient_id and settings.memory_enabled:
        try:
            memory = get_memory_store().recall(
                patient_id,
                query=request.query,
            )
            patient_context = memory.to_clinical_context(
                max_items=settings.rag_patient_context_max_items
            )
        except Exception:  # noqa: BLE001 - 患者背景失败不应阻断一般指南问答
            logger.warning("加载患者背景失败，按一般人群回答")
    try:
        result = get_rag_graph().invoke(
            {
                "query": request.query,
                "top_k": request.top_k,
                "latest_only": request.latest_only,
                "patient_id": patient_id,
                "patient_context": patient_context,
                "history_context": history_context,
            }
        )
    except LLMUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("指南检索失败")
        raise HTTPException(
            status_code=502,
            detail="指南检索失败，请检查模型或检索服务后重试。",
        ) from exc

    answer = result["answer"]
    chunks = result.get("chunks", [])
    citations = result.get("citations", [])
    if session is not None and service is not None:
        try:
            service.append_message(
                session.session_id,
                role="doctor",
                content={"type": "qa_question", "text": request.query},
            )
            service.append_message(
                session.session_id,
                role="assistant",
                content={
                    "type": "qa_answer",
                    "answer": answer.answer,
                    "insufficient_evidence": answer.insufficient_evidence,
                    "citations": [
                        citation.model_dump(mode="json") for citation in citations
                    ],
                },
                state_ref={
                    "rewritten_query": result.get("rewritten_query"),
                    "retrieval_confidence": float(
                        result.get("retrieval_confidence", 0.0)
                    ),
                    "chunk_ids": [chunk.chunk_id for chunk in chunks],
                    "history_chars": len(history_context),
                },
            )
        except Exception:  # noqa: BLE001 - 消息落盘失败不否定已生成的回答
            logger.warning("写入指南会话消息失败")
    return RAGQueryResponse(
        query=request.query,
        session_id=session.session_id if session is not None else None,
        patient_id=patient_id,
        patient_context=patient_context or None,
        rewritten_query=result.get("rewritten_query"),
        answer=answer.answer,
        insufficient_evidence=answer.insufficient_evidence,
        citations=[citation.model_dump(mode="json") for citation in citations],
        chunks=[chunk.model_dump(mode="json") for chunk in chunks],
        trace=result.get("trace", []),
        mode=settings.public_info(),
        latest_only=request.latest_only,
        retrieval_confidence=float(result.get("retrieval_confidence", 0.0)),
        low_retrieval_confidence=bool(result.get("low_retrieval_confidence", False)),
        retrieval_method=str(result.get("retrieval_method", "bm25")),
    )
