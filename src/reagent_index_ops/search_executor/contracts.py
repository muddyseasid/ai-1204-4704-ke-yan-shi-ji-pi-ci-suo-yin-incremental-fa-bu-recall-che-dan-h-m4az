"""M6 混合多路检索、异构融合与安全评测指标数据契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .pagination import (
    TEMP_RANGE_KEYS,
    AttributeConstraints,
    _extract_range_pair,
    parse_constraint_filters,
    parse_paging_spec,
    parse_preferred_vector,
    parse_relevant_lot_ids,
    paging_fingerprint_material,
)


class EmptyStateCode(str, Enum):
    """检索返回状态与显式空态码（TRAP-43）。"""

    OK = "OK"
    EMPTY_POST_RECALL = "EMPTY_POST_RECALL"
    EMPTY_EXPIRED_WINDOW = "EMPTY_EXPIRED_WINDOW"
    EMPTY_NO_MATCH = "EMPTY_NO_MATCH"
    EMPTY_NO_ACTIVE_GENERATION = "EMPTY_NO_ACTIVE_GENERATION"


@dataclass(frozen=True, init=False)
class SearchRequest:
    """科研试剂批次混合检索请求契约。

    除既有字段外，新增：

    * 温控区间 ``temp_min_c/temp_max_c`` 与危化等级上下限（``min/max_hazard_level``），
      作为检索链硬约束在所有召回通道之后统一过滤（TRAP-56）；
    * 分页续查 ``page/page_size``、``offset/limit`` 与不透明 ``cursor``（TRAP-57）；
    * ``preferred_vector`` 显式属性偏好向量，使倒排无字面重合时属性向量通道可独立召回。

    构造器同时接受 HTTP 层常见别名（如 ``temperature_max_c``、``hazard_cap``、
    ``min_purity``、``page_token``），别名归一化集中在 :meth:`from_payload` 与
    ``pagination`` 模块。
    """

    query: str
    top_k: int = 5
    query_time: str = "2026-06-15T00:00:00Z"
    attribute_profile: dict[str, Any] | None = None
    min_purity_pct: float | None = None
    required_grade: str | None = None
    relevant_lot_ids: tuple[str, ...] = ()
    bm25_scale: float = 1.0
    vector_scale: float = 1.0
    use_cache: bool = True
    temp_min_c: float | None = None
    temp_max_c: float | None = None
    min_hazard_level: int | None = None
    max_hazard_level: int | None = None
    page: int = 1
    page_size: int | None = None
    offset: int | None = None
    limit: int | None = None
    cursor: str | None = None
    preferred_vector: tuple[float, ...] | None = None

    def __init__(
        self,
        query: str = "",
        top_k: int = 5,
        query_time: str = "2026-06-15T00:00:00Z",
        attribute_profile: dict[str, Any] | None = None,
        min_purity_pct: float | None = None,
        required_grade: str | None = None,
        relevant_lot_ids: tuple[str, ...] | list[str] = (),
        bm25_scale: float = 1.0,
        vector_scale: float = 1.0,
        use_cache: bool = True,
        temp_min_c: float | None = None,
        temp_max_c: float | None = None,
        min_hazard_level: int | None = None,
        max_hazard_level: int | None = None,
        page: int = 1,
        page_size: int | None = None,
        offset: int | None = None,
        limit: int | None = None,
        cursor: str | None = None,
        preferred_vector: tuple[float, ...] | list[float] | None = None,
        **aliases: Any,
    ) -> None:
        # 容忍直接以别名字段构造请求（HTTP 入口已在 from_payload 中完成归一化）。
        def alias_value(names: tuple[str, ...], current: Any) -> Any:
            if current is not None:
                return current
            for name in names:
                if name in aliases and aliases[name] is not None:
                    return aliases[name]
            return None

        temp_min_c = alias_value(
            ("temperature_min_c", "min_temperature_c", "storage_temp_min_c", "min_storage_temp_c", "temp_min", "min_temp_c"),
            temp_min_c,
        )
        temp_max_c = alias_value(
            ("temperature_max_c", "max_temperature_c", "storage_temp_max_c", "max_storage_temp_c", "temp_max", "max_temp_c"),
            temp_max_c,
        )
        max_hazard_level = alias_value(
            ("max_hazard", "hazard_max", "hazard_cap", "hazard_level_max", "hazard_upper_bound"),
            max_hazard_level,
        )
        min_hazard_level = alias_value(
            ("min_hazard", "hazard_min", "hazard_level_min"),
            min_hazard_level,
        )
        min_purity_pct = alias_value(("min_purity", "purity_min"), min_purity_pct)
        required_grade = alias_value(("grade", "grade_filter"), required_grade)
        page = alias_value(("page_num", "page_number", "p", "page_index"), page)
        page_size = alias_value(("per_page", "page_limit", "size", "page_length"), page_size)
        offset = alias_value(("start", "start_offset"), offset)
        limit = alias_value(("fetch_size", "batch_size"), limit)
        cursor = alias_value(("page_cursor", "page_token", "next_cursor", "continuation_token", "search_cursor"), cursor)
        preferred_vector = alias_value(("query_vector", "preferred_vec"), preferred_vector)
        if "relevant_lots" in aliases and not relevant_lot_ids:
            relevant_lot_ids = aliases["relevant_lots"]
        if "relevant" in aliases and not relevant_lot_ids:
            relevant_lot_ids = aliases["relevant"]

        # 区间式别名（temp_range=[lo,hi] / {"min":..,"max":..}）补齐未显式给出的端点
        for range_key in TEMP_RANGE_KEYS:
            if range_key in aliases:
                pair = _extract_range_pair(aliases[range_key])
                if pair is not None:
                    lo, hi = pair
                    if temp_min_c is None and lo is not None:
                        temp_min_c = lo
                    if temp_max_c is None and hi is not None:
                        temp_max_c = hi

        if isinstance(relevant_lot_ids, str):
            relevant_lot_ids = (relevant_lot_ids,)
        if preferred_vector is not None and not isinstance(preferred_vector, tuple):
            preferred_vector = tuple(float(x) for x in preferred_vector)

        object.__setattr__(self, "query", str(query or ""))
        object.__setattr__(self, "top_k", max(1, int(top_k)))
        object.__setattr__(self, "query_time", str(query_time))
        object.__setattr__(self, "attribute_profile", attribute_profile)
        object.__setattr__(self, "min_purity_pct", _opt_float(min_purity_pct))
        object.__setattr__(self, "required_grade", str(required_grade) if required_grade is not None else None)
        object.__setattr__(self, "relevant_lot_ids", tuple(str(x) for x in relevant_lot_ids))
        object.__setattr__(self, "bm25_scale", float(bm25_scale))
        object.__setattr__(self, "vector_scale", float(vector_scale))
        object.__setattr__(self, "use_cache", bool(use_cache))
        object.__setattr__(self, "temp_min_c", _opt_float(temp_min_c))
        object.__setattr__(self, "temp_max_c", _opt_float(temp_max_c))
        object.__setattr__(self, "min_hazard_level", _opt_int(min_hazard_level))
        object.__setattr__(self, "max_hazard_level", _opt_int(max_hazard_level))
        object.__setattr__(self, "page", max(1, int(page or 1)))
        object.__setattr__(self, "page_size", _opt_int(page_size))
        object.__setattr__(self, "offset", _opt_int(offset))
        object.__setattr__(self, "limit", _opt_int(limit))
        object.__setattr__(self, "cursor", str(cursor) if cursor else None)
        object.__setattr__(self, "preferred_vector", preferred_vector)

        constraints = AttributeConstraints(
            temp_min_c=self.temp_min_c,
            temp_max_c=self.temp_max_c,
            min_hazard_level=self.min_hazard_level,
            max_hazard_level=self.max_hazard_level,
        )
        constraints.validate()

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "SearchRequest":
        """从 HTTP JSON 请求体构造请求，集中完成别名归一化与参数校验。"""
        payload = payload if isinstance(payload, dict) else {}
        top_k = int(payload.get("top_k", 5))
        paging = parse_paging_spec(payload, top_k=top_k)
        constraints = parse_constraint_filters(payload)
        preferred_vector = parse_preferred_vector(payload)
        relevant = parse_relevant_lot_ids(payload)

        use_cache_raw = payload.get("use_cache", True)
        if isinstance(use_cache_raw, str):
            use_cache = use_cache_raw.strip().lower() not in ("0", "false", "no", "off")
        else:
            use_cache = bool(use_cache_raw)

        profile = payload.get("attribute_profile")
        if profile is not None and not isinstance(profile, dict):
            raise ValueError("attribute_profile 必须是 JSON 对象")

        return cls(
            query=str(payload.get("query", "") or ""),
            top_k=top_k,
            query_time=str(payload.get("query_time", "2026-06-15T00:00:00Z")),
            attribute_profile=profile,
            min_purity_pct=payload.get("min_purity_pct", payload.get("min_purity")),
            required_grade=payload.get("required_grade", payload.get("grade")),
            relevant_lot_ids=relevant,
            bm25_scale=payload.get("bm25_scale", 1.0),
            vector_scale=payload.get("vector_scale", 1.0),
            use_cache=use_cache,
            temp_min_c=constraints.temp_min_c,
            temp_max_c=constraints.temp_max_c,
            min_hazard_level=constraints.min_hazard_level,
            max_hazard_level=constraints.max_hazard_level,
            page=paging.page,
            page_size=paging.page_size,
            offset=paging.offset,
            limit=paging.limit,
            cursor=paging.cursor,
            preferred_vector=preferred_vector,
        )

    def constraints(self) -> AttributeConstraints:
        return AttributeConstraints(
            temp_min_c=self.temp_min_c,
            temp_max_c=self.temp_max_c,
            min_hazard_level=self.min_hazard_level,
            max_hazard_level=self.max_hazard_level,
        )

    def effective_page_size(self) -> int:
        if self.page_size and self.page_size > 0:
            return int(self.page_size)
        if self.limit and self.limit > 0:
            return int(self.limit)
        return max(1, int(self.top_k))

    def paging_fingerprint(self) -> str:
        """跨页游标绑定指纹：同一会话续查必须保持查询/约束/页大小一致。"""
        return paging_fingerprint_material(
            query=self.query,
            query_time=self.query_time,
            attribute_profile=self.attribute_profile,
            preferred_vector=self.preferred_vector,
            min_purity_pct=self.min_purity_pct,
            required_grade=self.required_grade,
            constraints=self.constraints(),
            page_size=self.effective_page_size(),
        )

    def signature_payload(self) -> dict[str, Any]:
        return {
            "query": self.query.strip(),
            "top_k": int(self.top_k),
            "query_time": self.query_time,
            "attribute_profile": self.attribute_profile,
            "min_purity_pct": self.min_purity_pct,
            "required_grade": self.required_grade,
            "relevant_lot_ids": sorted(self.relevant_lot_ids),
            "temp_min_c": self.temp_min_c,
            "temp_max_c": self.temp_max_c,
            "min_hazard_level": self.min_hazard_level,
            "max_hazard_level": self.max_hazard_level,
            "page": int(self.page),
            "page_size": self.page_size,
            "offset": self.offset,
            "limit": self.limit,
            "cursor": self.cursor,
            "preferred_vector": list(self.preferred_vector) if self.preferred_vector is not None else None,
        }


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


@dataclass(frozen=True)
class SearchHit:
    """单条试剂批次命中结果及多路打分明细。"""

    rank: int
    lot_id: str
    reagent_code: str
    cas_no: str
    reagent_name: str
    grade: str
    purity_pct: float
    supplier: str
    valid_from: str
    valid_until: str
    bm25_score: float
    vector_cosine: float
    fused_score: float
    softmax_prob: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "lot_id": self.lot_id,
            "reagent_code": self.reagent_code,
            "cas_no": self.cas_no,
            "reagent_name": self.reagent_name,
            "grade": self.grade,
            "purity_pct": self.purity_pct,
            "supplier": self.supplier,
            "valid_from": self.valid_from,
            "valid_until": self.valid_until,
            "bm25_score": self.bm25_score,
            "vector_cosine": self.vector_cosine,
            "fused_score": self.fused_score,
            "softmax_prob": self.softmax_prob,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SearchHit:
        return cls(
            rank=int(data["rank"]),
            lot_id=str(data["lot_id"]),
            reagent_code=str(data["reagent_code"]),
            cas_no=str(data["cas_no"]),
            reagent_name=str(data["reagent_name"]),
            grade=str(data["grade"]),
            purity_pct=float(data["purity_pct"]),
            supplier=str(data["supplier"]),
            valid_from=str(data["valid_from"]),
            valid_until=str(data["valid_until"]),
            bm25_score=float(data["bm25_score"]),
            vector_cosine=float(data["vector_cosine"]),
            fused_score=float(data["fused_score"]),
            softmax_prob=float(data["softmax_prob"]),
        )


@dataclass(frozen=True)
class EvaluationMetrics:
    """防 0/0 崩溃的安全检索评测指标（TRAP-43）。"""

    precision_at_k: float
    recall_at_k: float
    ndcg_at_k: float
    mrr: float
    evaluated_k: int
    relevant_count: int
    undefined_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "precision_at_k": self.precision_at_k,
            "recall_at_k": self.recall_at_k,
            "ndcg_at_k": self.ndcg_at_k,
            "mrr": self.mrr,
            "evaluated_k": self.evaluated_k,
            "relevant_count": self.relevant_count,
            "undefined_reason": self.undefined_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvaluationMetrics:
        return cls(
            precision_at_k=float(data["precision_at_k"]),
            recall_at_k=float(data["recall_at_k"]),
            ndcg_at_k=float(data["ndcg_at_k"]),
            mrr=float(data["mrr"]),
            evaluated_k=int(data["evaluated_k"]),
            relevant_count=int(data["relevant_count"]),
            undefined_reason=data.get("undefined_reason"),
        )


@dataclass(frozen=True)
class SearchResponse:
    """单条检索响应对象。"""

    query: str
    generation_id: str | None
    cache_fingerprint: str
    cache_hit: bool
    empty_state_code: EmptyStateCode
    suppressed_by_tombstone: int
    suppressed_by_expiry: int
    hits: tuple[SearchHit, ...]
    metrics: EvaluationMetrics
    suppressed_by_attribute: int = 0
    total: int = 0
    page: int = 1
    page_size: int = 5
    offset: int = 0
    has_more: bool = False
    cursor: str | None = None
    next_cursor: str | None = None
    recall: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "generation_id": self.generation_id,
            "cache_fingerprint": self.cache_fingerprint,
            "cache_hit": self.cache_hit,
            "empty_state_code": self.empty_state_code.value,
            "suppressed_by_tombstone": self.suppressed_by_tombstone,
            "suppressed_by_expiry": self.suppressed_by_expiry,
            "suppressed_by_attribute": self.suppressed_by_attribute,
            "hit_count": len(self.hits),
            "hits": [item.to_dict() for item in self.hits],
            "metrics": self.metrics.to_dict(),
            "total": self.total,
            "page": self.page,
            "page_size": self.page_size,
            "offset": self.offset,
            "has_more": self.has_more,
            "cursor": self.cursor,
            "next_cursor": self.next_cursor,
            # 兼容不同调用方的分页字段命名习惯
            "page_token": self.next_cursor,
            "next_page_token": self.next_cursor,
            "next_offset": (self.offset + len(self.hits)) if self.hits else self.offset,
            "pagination": {
                "page": self.page,
                "page_size": self.page_size,
                "offset": self.offset,
                "total": self.total,
                "has_more": self.has_more,
                "cursor": self.cursor,
                "next_cursor": self.next_cursor,
            },
            "recall": dict(self.recall),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], cache_hit: bool) -> SearchResponse:
        return cls(
            query=str(data["query"]),
            generation_id=data.get("generation_id"),
            cache_fingerprint=str(data["cache_fingerprint"]),
            cache_hit=cache_hit,
            empty_state_code=EmptyStateCode(str(data["empty_state_code"])),
            suppressed_by_tombstone=int(data["suppressed_by_tombstone"]),
            suppressed_by_expiry=int(data["suppressed_by_expiry"]),
            hits=tuple(SearchHit.from_dict(item) for item in data.get("hits", [])),
            metrics=EvaluationMetrics.from_dict(data["metrics"]),
            suppressed_by_attribute=int(data.get("suppressed_by_attribute", 0)),
            total=int(data.get("total", 0)),
            page=int(data.get("page", 1)),
            page_size=int(data.get("page_size", 5)),
            offset=int(data.get("offset", 0)),
            has_more=bool(data.get("has_more", False)),
            cursor=data.get("cursor"),
            next_cursor=data.get("next_cursor"),
            recall=dict(data.get("recall", {})),
        )


@dataclass(frozen=True)
class BatchSearchResponse:
    """批量拼批检索响应对象，每条结果与单独执行严格保持批不变性（TRAP-53）。"""

    generation_id: str | None
    cache_fingerprint: str
    results: tuple[SearchResponse, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "cache_fingerprint": self.cache_fingerprint,
            "batch_size": len(self.results),
            "results": [item.to_dict() for item in self.results],
        }
