"""FastAPI 服务入口。"""

from __future__ import annotations

import logging
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..alerts import evaluate_memory_alerts
from ..config import get_settings
from ..export import markdown_to_docx
from ..graph.emr_graph import get_emr_graph
from ..llm import LLMUnavailableError
from ..memory import get_memory_store
from ..metrics import (
    HTTP_REQUEST_LATENCY_MS,
    HTTP_REQUESTS_TOTAL,
    MEMORY_CONFLICTS_TOTAL,
    METRICS,
    escape_label_value,
)
from ..rag.graph import get_rag_graph
from ..rag.retriever import get_retriever
from ..review import ReviewQueueConflict, get_review_queue
from ..review_edits import ReviewEditError, apply_field_updates
from ..schemas.emr import EMRExtraction
from ..schemas.review import ReviewFieldUpdate, ReviewItem
from ..security import (
    Principal,
    actor_for,
    require_role,
    validate_rbac_settings,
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


class EMRGenerateResponse(BaseModel):
    thread_id: str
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


class RAGQueryResponse(BaseModel):
    query: str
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
    yield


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


@app.post("/api/emr/generate", response_model=EMRGenerateResponse)
def generate_emr(
    request: EMRGenerateRequest,
    _principal: DoctorPrincipal,
):
    settings = get_settings()
    if len(request.dialogue) > settings.max_dialogue_chars:
        raise HTTPException(
            status_code=413,
            detail=f"对话过长（{len(request.dialogue)} 字符），请拆分为不超过 "
            f"{settings.max_dialogue_chars} 字符的片段。",
        )
    thread_id = uuid4().hex
    try:
        result = get_emr_graph().invoke(
            {
                "dialogue_raw": request.dialogue,
                "patient_id": request.patient_id,
                "case_id": thread_id,
            }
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
    validation_payload = validation.model_dump(mode="json")
    validation_payload["summary"] = validation.counts()
    extraction = result["extraction"]
    return EMRGenerateResponse(
        thread_id=thread_id,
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
    if request.decision == "approved" and item.patient_scope and item.extraction:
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
    return {
        "item": item.model_dump(mode="json"),
        "memory_write": memory_result,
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
    body += _alerts_prometheus(store)
    return PlainTextResponse(
        body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/api/guidelines/query", response_model=RAGQueryResponse)
def query_guidelines(
    request: RAGQueryRequest,
    _principal: ViewerPrincipal,
):
    settings = get_settings()
    patient_context = ""
    if request.patient_id and settings.memory_enabled:
        try:
            memory = get_memory_store().recall(
                request.patient_id,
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
                "patient_id": request.patient_id,
                "patient_context": patient_context,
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
    return RAGQueryResponse(
        query=request.query,
        patient_id=request.patient_id,
        patient_context=patient_context or None,
        rewritten_query=result.get("rewritten_query"),
        answer=answer.answer,
        insufficient_evidence=answer.insufficient_evidence,
        citations=[
            citation.model_dump(mode="json") for citation in result.get("citations", [])
        ],
        chunks=[chunk.model_dump(mode="json") for chunk in chunks],
        trace=result.get("trace", []),
        mode=settings.public_info(),
        latest_only=request.latest_only,
        retrieval_confidence=float(result.get("retrieval_confidence", 0.0)),
        low_retrieval_confidence=bool(result.get("low_retrieval_confidence", False)),
        retrieval_method=str(result.get("retrieval_method", "bm25")),
    )
