"""指南混合检索：BM25 + 可选向量检索，RRF 融合。"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from functools import lru_cache

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

jieba.setLogLevel(logging.WARNING)

from ..config import get_settings
from ..llm import get_embedding_model
from ..schemas.rag import GuidelineChunk
from ..validation.numeric import normalize_medical_text
from .ingest import load_chunks

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "或",
    "及",
    "等",
    "是",
    "在",
    "对",
    "为",
    "有",
    "无",
    "并",
    "中",
    "后",
    "前",
    "上",
    "下",
    "吗",
    "呢",
    "如何",
    "什么",
    "哪些",
    "是否",
    "可以",
    "需要",
    "应该",
}

_EXPANSIONS = {
    "心梗": ["心肌梗死"],
    "心衰": ["心力衰竭"],
    "房颤": ["心房颤动"],
    "降脂": ["血脂", "他汀"],
    "血压高": ["高血压"],
    "胆固醇": ["血脂", "LDL-C"],
    "低密度脂蛋白": ["LDL-C", "血脂"],
    "支架": ["PCI", "药物洗脱支架"],
    "抗凝": ["抗凝", "华法林", "利伐沙班"],
}


def tokenize(text: str) -> list[str]:
    text = normalize_medical_text(text)
    tokens: list[str] = []
    for token in jieba.cut(text):
        token = token.strip().lower()
        if not token or re.fullmatch(r"[\W_]+", token):
            continue
        if token in _STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def expand_query(query: str) -> str:
    additions: list[str] = []
    for key, values in _EXPANSIONS.items():
        if key in query:
            additions.extend(values)
    if additions:
        return query + " " + " ".join(additions)
    return query


class DenseIndex:
    """可选的 OpenAI 兼容 embedding 索引。未配置或调用失败时自动禁用。"""

    def __init__(self, chunks: list[GuidelineChunk]):
        self.embeddings = get_embedding_model()
        self.enabled = False
        self.vectors: np.ndarray | None = None
        if self.embeddings is None or not chunks:
            return
        try:
            vectors = np.asarray(
                self.embeddings.embed_documents([chunk.text for chunk in chunks]),
                dtype=np.float32,
            )
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self.vectors = vectors / norms
            self.enabled = True
            logger.info("向量索引已启用，共 %s 个 chunk", len(chunks))
        except Exception as exc:  # noqa: BLE001 - 外部服务不可用时降级
            logger.warning("向量索引构建失败，回退到 BM25：%s", exc)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        if not self.enabled or self.vectors is None or self.embeddings is None:
            return []
        try:
            query_vector = np.asarray(self.embeddings.embed_query(query), dtype=np.float32)
            norm = np.linalg.norm(query_vector)
            if norm == 0:
                return []
            scores = self.vectors @ (query_vector / norm)
            order = np.argsort(-scores)[:top_k]
            return [(int(index), float(scores[index])) for index in order]
        except Exception as exc:  # noqa: BLE001
            logger.warning("向量检索失败，本次回退到 BM25：%s", exc)
            return []


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[GuidelineChunk]
    confidence: float
    method: str
    low_confidence: bool
    latest_only: bool
    version_filtered: int
    bm25_top: float
    dense_top: float


class HybridRetriever:
    def __init__(self, chunks: list[GuidelineChunk]):
        self.chunks = chunks
        self.corpus_tokens = [tokenize(chunk.text) for chunk in chunks]
        self.bm25 = BM25Okapi(self.corpus_tokens) if self.corpus_tokens else None
        self.dense = DenseIndex(chunks)

    def _rank(self, query: str, fetch_k: int) -> tuple[list[GuidelineChunk], float, float, str]:
        if not self.chunks or self.bm25 is None:
            return [], 0.0, 0.0, "none"
        expanded = expand_query(query)
        query_tokens = tokenize(expanded)
        bm25_scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float32)
        bm25_top = float(bm25_scores.max(initial=0.0)) if bm25_scores.size else 0.0
        bm25_order = np.argsort(-bm25_scores)[:fetch_k]
        dense_results = self.dense.search(expanded, fetch_k)
        dense_top = dense_results[0][1] if dense_results else 0.0

        if not dense_results:
            results = [
                self.chunks[int(index)].model_copy(
                    update={"score": float(bm25_scores[int(index)])}
                )
                for index in bm25_order
                if float(bm25_scores[int(index)]) > 0
            ]
            return results, bm25_top, dense_top, "bm25"

        fused: dict[int, float] = {}
        if bm25_top > 0:
            for rank, index in enumerate(bm25_order, start=1):
                fused[int(index)] = fused.get(int(index), 0.0) + 1.0 / (60 + rank)
        for rank, (index, _) in enumerate(dense_results, start=1):
            fused[index] = fused.get(index, 0.0) + 1.0 / (60 + rank)
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        results = [
            self.chunks[index].model_copy(update={"score": score})
            for index, score in ranked
        ]
        return results, bm25_top, dense_top, "hybrid"

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        *,
        latest_only: bool = True,
    ) -> RetrievalResult:
        settings = get_settings()
        fetch_k = max(top_k * 6, 30)
        ranked, bm25_top, dense_top, method = self._rank(query, fetch_k)
        if method == "hybrid":
            confidence = max(min(1.0, bm25_top / 5.0), dense_top)
            low_confidence = (
                bm25_top < settings.rag_min_bm25_score
                and dense_top < settings.rag_min_dense_score
            )
        else:
            confidence = min(1.0, bm25_top / 5.0)
            low_confidence = bm25_top < settings.rag_min_bm25_score

        version_filtered = 0
        if latest_only and ranked:
            latest: dict[str, int] = {}
            for chunk in self.chunks:
                family = chunk.guideline_family or chunk.guideline
                latest[family] = max(latest.get(family, 0), chunk.year or 0)
            filtered: list[GuidelineChunk] = []
            for chunk in ranked:
                family = chunk.guideline_family or chunk.guideline
                if (chunk.year or 0) == latest.get(family, chunk.year or 0):
                    filtered.append(chunk)
                else:
                    version_filtered += 1
            ranked = filtered

        chunks = ranked[:top_k]
        if not chunks:
            low_confidence = True
            confidence = 0.0
        return RetrievalResult(
            chunks=chunks,
            confidence=round(confidence, 4),
            method=method,
            low_confidence=low_confidence,
            latest_only=latest_only,
            version_filtered=version_filtered,
            bm25_top=round(bm25_top, 4),
            dense_top=round(dense_top, 4),
        )

    def search(self, query: str, top_k: int = 6) -> list[GuidelineChunk]:
        return self.retrieve(query, top_k).chunks

    def stats(self) -> dict:
        guidelines = sorted(
            {
                (
                    f"{chunk.guideline}（{chunk.year}）"
                    if chunk.year and str(chunk.year) not in chunk.guideline
                    else chunk.guideline
                )
                for chunk in self.chunks
            }
        )
        families = sorted(
            {chunk.guideline_family for chunk in self.chunks if chunk.guideline_family}
        )
        return {
            "chunks": len(self.chunks),
            "guidelines": guidelines,
            "families": families,
            "dense_embeddings": self.dense.enabled,
            "latest_only_default": True,
        }


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    chunks = load_chunks(get_settings().guideline_dir)
    if not chunks:
        logger.warning("指南语料为空：%s", get_settings().guideline_dir)
    return HybridRetriever(chunks)
