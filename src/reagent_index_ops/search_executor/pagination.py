"""跨页续查游标编解码、分页规格解析与温控/危化硬约束归一化（TRAP-56/57）。

设计要点：

* 温控区间 ``[temp_min_c, temp_max_c]`` 与危化等级上限 ``max_hazard_level`` 是
  检索链路上的**硬合规闸门**，在倒排通道与属性向量通道召回之后、融合排序之前
  统一生效，任何通道召回的候选都不能绕过。
* 跨页续查使用不依赖服务端会话的不透明游标：游标钉住首页所绑定的不可变索引世代
  与稳定排序基序（base order）中的边界下标；后续页沿该基序**单向前进**，并对
  最新墓碑/合规条件做实时过滤。因此切代（游标世代快照不可变）或撤单（仅追加
  墓碑删除）并发时，已发批次不会重复、已撤批次不会漏出。
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from typing import Any

from reagent_index_ops.core.index_catalog import canonical_digest

CURSOR_VERSION = 1
CURSOR_PREFIX = "RPC1"  # reagent pagination cursor v1

# ---------------------------------------------------------------------------
# 属性硬约束
# ---------------------------------------------------------------------------

TEMP_MIN_ALIASES: tuple[str, ...] = (
    "temp_min_c",
    "temperature_min_c",
    "min_temperature_c",
    "storage_temp_min_c",
    "min_storage_temp_c",
    "temp_min",
    "min_temp_c",
    "temperature_low_c",
    "temp_low_c",
    "temp_low",
    "min_temperature",
)

TEMP_MAX_ALIASES: tuple[str, ...] = (
    "temp_max_c",
    "temperature_max_c",
    "max_temperature_c",
    "storage_temp_max_c",
    "max_storage_temp_c",
    "temp_max",
    "max_temp_c",
    "temperature_high_c",
    "temp_high_c",
    "temp_high",
    "max_temperature",
)

HAZARD_MIN_ALIASES: tuple[str, ...] = (
    "min_hazard_level",
    "min_hazard",
    "hazard_min",
    "hazard_level_min",
    "hazard_grade_min",
)

HAZARD_MAX_ALIASES: tuple[str, ...] = (
    "max_hazard_level",
    "max_hazard",
    "hazard_max",
    "hazard_cap",
    "hazard_level_max",
    "hazard_grade_max",
    "hazard_upper_bound",
)

TEMP_RANGE_KEYS: tuple[str, ...] = (
    "temp_range",
    "temperature_range",
    "storage_temp_range",
    "temperature_range_c",
    "temp_interval",
    "temperature_interval",
)

PAGE_ALIASES: tuple[str, ...] = ("page", "page_num", "page_number", "p", "page_index")
PAGE_SIZE_ALIASES: tuple[str, ...] = (
    "page_size",
    "per_page",
    "page_limit",
    "page_size_max",
    "size",
    "page_length",
)
OFFSET_ALIASES: tuple[str, ...] = ("offset", "start", "start_offset")
LIMIT_ALIASES: tuple[str, ...] = ("limit", "fetch_size", "batch_size")
CURSOR_ALIASES: tuple[str, ...] = (
    "cursor",
    "page_cursor",
    "page_token",
    "next_cursor",
    "continuation_token",
    "search_cursor",
)
PREFERRED_VECTOR_ALIASES: tuple[str, ...] = ("preferred_vector", "query_vector", "preferred_vec")
MIN_PURITY_ALIASES: tuple[str, ...] = ("min_purity_pct", "min_purity", "purity_min")
GRADE_ALIASES: tuple[str, ...] = ("required_grade", "grade", "grade_filter")
RELEVANT_ALIASES: tuple[str, ...] = ("relevant_lot_ids", "relevant_lots", "relevant")


def _as_optional_float(value: Any, field_name: str) -> float | None:
    if value is None or value == "":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"参数 {field_name} 必须是数值，收到：{value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"参数 {field_name} 不允许 NaN/Inf")
    return result


def _as_optional_int(value: Any, field_name: str) -> int | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError) as exc:
        try:
            return int(float(value))
        except (TypeError, ValueError) as exc2:
            raise ValueError(f"参数 {field_name} 必须是整数，收到：{value!r}") from exc2


def _as_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "on"):
        return True
    if text in ("0", "false", "no", "n", "off"):
        return False
    return default


def _extract_range_pair(raw: Any) -> tuple[float | None, float | None] | None:
    """从 ``[lo, hi]`` 数组或 ``{"min":..,"max":..}`` 结构解析区间。"""
    if raw is None:
        return None
    if isinstance(raw, dict):
        lo = raw.get("min", raw.get("lower", raw.get("from", raw.get("start"))))
        hi = raw.get("max", raw.get("upper", raw.get("to", raw.get("end"))))
        return _as_optional_float(lo, "range_min"), _as_optional_float(hi, "range_max")
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (
            _as_optional_float(raw[0], "range_min"),
            _as_optional_float(raw[1], "range_max"),
        )
    return None


@dataclass(frozen=True)
class AttributeConstraints:
    """温控区间与危化等级上下限硬约束（None 表示该方向不限制）。"""

    temp_min_c: float | None = None
    temp_max_c: float | None = None
    min_hazard_level: int | None = None
    max_hazard_level: int | None = None

    def validate(self) -> None:
        if self.temp_min_c is not None and self.temp_max_c is not None:
            if self.temp_min_c > self.temp_max_c + 1e-12:
                raise ValueError(
                    f"温控区间非法：temp_min_c={self.temp_min_c} 大于 temp_max_c={self.temp_max_c}"
                )
        if self.min_hazard_level is not None and self.max_hazard_level is not None:
            if self.min_hazard_level > self.max_hazard_level:
                raise ValueError(
                    f"危化等级区间非法：min_hazard_level={self.min_hazard_level} "
                    f"大于 max_hazard_level={self.max_hazard_level}"
                )
        for name, value in (
            ("min_hazard_level", self.min_hazard_level),
            ("max_hazard_level", self.max_hazard_level),
        ):
            if value is not None and not (0 <= int(value) <= 4):
                raise ValueError(f"危化等级 {name} 必须落在 0..4，收到 {value}")

    def signature(self) -> dict[str, Any]:
        return {
            "temp_min_c": self.temp_min_c,
            "temp_max_c": self.temp_max_c,
            "min_hazard_level": self.min_hazard_level,
            "max_hazard_level": self.max_hazard_level,
        }

    def is_empty(self) -> bool:
        return all(
            value is None
            for value in (
                self.temp_min_c,
                self.temp_max_c,
                self.min_hazard_level,
                self.max_hazard_level,
            )
        )


def _first_present(payload: dict[str, Any], aliases: tuple[str, ...]) -> tuple[str, Any] | None:
    for key in aliases:
        if key in payload and payload[key] is not None:
            return key, payload[key]
    return None


def parse_constraint_filters(payload: dict[str, Any]) -> AttributeConstraints:
    """从检索请求体（含 ``attribute_profile`` 嵌套偏好）解析温控/危化硬约束。

    同时接受本引擎规范字段与常见别名（``temperature_max_c``、``hazard_cap``、
    ``temp_range`` 等），保证经现有 HTTP 检索入口的不同调用方都能让约束实质生效。
    """

    profile = payload.get("attribute_profile")
    nested: dict[str, Any] = profile if isinstance(profile, dict) else {}

    def resolve(aliases: tuple[str, ...]) -> Any:
        top = _first_present(payload, aliases)
        if top is not None:
            return top[1]
        nested_hit = _first_present(nested, aliases)
        return nested_hit[1] if nested_hit is not None else None

    temp_min = _as_optional_float(resolve(TEMP_MIN_ALIASES), "temp_min_c")
    temp_max = _as_optional_float(resolve(TEMP_MAX_ALIASES), "temp_max_c")
    hazard_min = _as_optional_int(resolve(HAZARD_MIN_ALIASES), "min_hazard_level")
    hazard_max = _as_optional_int(resolve(HAZARD_MAX_ALIASES), "max_hazard_level")

    for range_key in TEMP_RANGE_KEYS:
        raw_range = payload.get(range_key)
        if raw_range is None and range_key in nested:
            raw_range = nested.get(range_key)
        pair = _extract_range_pair(raw_range)
        if pair is not None:
            lo, hi = pair
            if temp_min is None and lo is not None:
                temp_min = lo
            if temp_max is None and hi is not None:
                temp_max = hi

    constraints = AttributeConstraints(
        temp_min_c=temp_min,
        temp_max_c=temp_max,
        min_hazard_level=hazard_min,
        max_hazard_level=hazard_max,
    )
    constraints.validate()
    return constraints


@dataclass(frozen=True)
class PagingSpec:
    """归一化后的分页规格。"""

    page: int = 1
    page_size: int = 5
    offset: int | None = None
    limit: int | None = None
    cursor: str | None = None

    def effective_size(self, top_k: int) -> int:
        if self.page_size and self.page_size > 0:
            return int(self.page_size)
        if self.limit and self.limit > 0:
            return int(self.limit)
        return max(1, int(top_k))

    @property
    def mode(self) -> str:
        if self.cursor:
            return "cursor"
        if self.offset is not None:
            return "offset"
        return "page"


def parse_paging_spec(payload: dict[str, Any], top_k: int = 5) -> PagingSpec:
    """解析分页参数，兼容 page/page_size、offset/limit 与游标三类续查写法。"""

    page_hit = _first_present(payload, PAGE_ALIASES)
    page = _as_optional_int(page_hit[1], "page") if page_hit else 1
    page = max(1, page or 1)

    size_hit = _first_present(payload, PAGE_SIZE_ALIASES)
    page_size = _as_optional_int(size_hit[1], "page_size") if size_hit else None
    if page_size is not None and page_size <= 0:
        raise ValueError("page_size 必须为正整数")

    offset_hit = _first_present(payload, OFFSET_ALIASES)
    offset = _as_optional_int(offset_hit[1], "offset") if offset_hit else None
    if offset is not None and offset < 0:
        raise ValueError("offset 不能为负数")

    limit_hit = _first_present(payload, LIMIT_ALIASES)
    limit = _as_optional_int(limit_hit[1], "limit") if limit_hit else None
    if limit is not None and limit <= 0:
        raise ValueError("limit 必须为正整数")

    cursor_hit = _first_present(payload, CURSOR_ALIASES)
    cursor = str(cursor_hit[1]).strip() if cursor_hit else None
    if cursor == "":
        cursor = None

    spec = PagingSpec(
        page=page,
        page_size=page_size,
        offset=offset,
        limit=limit,
        cursor=cursor,
    )
    # 触发一次有效页大小解析，便于上层尽早校验
    spec.effective_size(top_k)
    return spec


def parse_preferred_vector(payload: dict[str, Any]) -> tuple[float, ...] | None:
    """解析调用方显式给定的偏好属性向量（SPEC 中的 preferred_vector）。"""
    hit = _first_present(payload, PREFERRED_VECTOR_ALIASES)
    if hit is None:
        profile = payload.get("attribute_profile")
        if isinstance(profile, dict) and isinstance(profile.get("vector"), (list, tuple)):
            hit = ("attribute_profile.vector", profile["vector"])
    if hit is None:
        return None
    raw_vec = hit[1]
    if not isinstance(raw_vec, (list, tuple)):
        raise ValueError("preferred_vector 必须是长度为 8 的数值数组")
    if len(raw_vec) != 8:
        raise ValueError(f"preferred_vector 维度必须为 8，收到 {len(raw_vec)}")
    vec = tuple(float(x) for x in raw_vec)
    if not all(math.isfinite(x) for x in vec):
        raise ValueError("preferred_vector 不允许 NaN/Inf")
    return vec


def parse_relevant_lot_ids(payload: dict[str, Any]) -> tuple[str, ...]:
    hit = _first_present(payload, RELEVANT_ALIASES)
    raw = hit[1] if hit else ()
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = [raw]
    return tuple(str(item) for item in raw)


def encode_cursor(
    *,
    generation_id: str,
    after_lot_id: str,
    after_index: int,
    page_size: int,
    fingerprint: str,
) -> str:
    """将跨页边界编码为不透明、URL 安全的续查游标。"""
    body = {
        "v": CURSOR_VERSION,
        "g": generation_id,
        "a": after_lot_id,
        "i": int(after_index),
        "s": int(page_size),
        "f": fingerprint[:16],
    }
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    token = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    return f"{CURSOR_PREFIX}.{token}"


def decode_cursor(cursor: str | None) -> dict[str, Any] | None:
    """解码游标；任何篡改/损坏/版本不符都返回 None（调用方回退为首页）。"""
    if not cursor or not isinstance(cursor, str):
        return None
    text = cursor.strip()
    prefix = f"{CURSOR_PREFIX}."
    if not text.startswith(prefix):
        return None
    token = text[len(prefix):]
    padding = "=" * (-len(token) % 4)
    try:
        raw = base64.urlsafe_b64decode(token + padding)
        body = json.loads(raw.decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(body, dict) or body.get("v") != CURSOR_VERSION:
        return None
    if not isinstance(body.get("g"), str) or not isinstance(body.get("a"), str):
        return None
    try:
        body["i"] = int(body.get("i", -1))
        body["s"] = int(body.get("s", 0))
    except (TypeError, ValueError):
        return None
    if body["i"] < 0:
        return None
    return body


def paging_fingerprint_material(
    *,
    query: str,
    query_time: str,
    attribute_profile: dict[str, Any] | None,
    preferred_vector: tuple[float, ...] | None,
    min_purity_pct: float | None,
    required_grade: str | None,
    constraints: AttributeConstraints,
    page_size: int,
) -> str:
    """生成跨页会话绑定指纹（不含 cursor/page/offset，避免自引用）。"""
    return canonical_digest(
        {
            "query": (query or "").strip(),
            "query_time": query_time,
            "attribute_profile": attribute_profile,
            "preferred_vector": list(preferred_vector) if preferred_vector is not None else None,
            "min_purity_pct": min_purity_pct,
            "required_grade": required_grade,
            "constraints": constraints.signature(),
            "page_size": int(page_size),
        }
    )
