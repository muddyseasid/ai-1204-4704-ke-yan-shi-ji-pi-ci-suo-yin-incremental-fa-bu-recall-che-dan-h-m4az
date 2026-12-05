"""多路混合检索、LogSumExp 数值稳定打分（TRAP-31）、分位数/RRF 异构融合（TRAP-50）与安全空态指标引擎（TRAP-43）。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .contracts import EmptyStateCode, EvaluationMetrics, SearchHit


DEFAULT_PREFERENCE_VECTOR: tuple[float, ...] = (
    0.421637,
    0.337310,
    0.295146,
    0.337310,
    0.337310,
    0.337310,
    0.421637,
    0.337310,
)


def parse_query_epoch_sec(query_time: str) -> int:
    """解析检索时刻 ISO-8601 UTC 字符串为整数时间戳。"""
    cleaned = query_time.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return int(dt.timestamp())


def stable_logsumexp(values: list[float], temperature: float = 1.0) -> float:
    """平移不变 LogSumExp 计算，防止极端大值上溢与极端负值下溢（TRAP-31）。"""
    if not values:
        return float("-inf")
    tau = max(float(temperature), 1e-9)
    scaled = [float(v) / tau for v in values]
    max_val = max(scaled)
    acc = sum(math.exp(v - max_val) for v in scaled)
    return max_val + math.log(acc)


def stable_softmax(values: list[float], temperature: float = 1.0) -> list[float]:
    """基于平移不变 LogSumExp 的数值稳定 Softmax 归一化（TRAP-31）。"""
    if not values:
        return []
    tau = max(float(temperature), 1e-9)
    lse = stable_logsumexp(values, temperature=tau)
    probs = [math.exp((float(v) / tau) - lse) for v in values]
    total = sum(probs)
    if total <= 0.0 or not math.isfinite(total):
        uniform = 1.0 / len(values)
        return [round(uniform, 8) for _ in values]
    return [round(p / total, 8) for p in probs]


def cosine_similarity(vec_a: tuple[float, ...] | list[float], vec_b: tuple[float, ...] | list[float]) -> float:
    """计算两个等长属性向量的余弦相似度，零向量安全返回 0.0。"""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(float(a) * float(a) for a in vec_a))
    nb = math.sqrt(sum(float(b) * float(b) for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def compute_bm25f_scores(
    snapshot: dict[str, Any],
    query_tokens: list[str],
    bm25f_cfg: dict[str, Any],
) -> dict[str, float]:
    """在索引世代快照上计算多域加权 BM25F 相关性分。"""
    documents: dict[str, dict[str, Any]] = snapshot.get("documents", {})
    postings: dict[str, list[dict[str, Any]]] = snapshot.get("postings", {})
    doc_freq: dict[str, int] = snapshot.get("doc_freq", {})
    avg_fl: dict[str, float] = snapshot.get("avg_field_lengths", {})
    total_docs = len(documents)
    if total_docs == 0 or not query_tokens:
        return {}

    k1 = float(bm25f_cfg.get("k1", 1.35))
    field_weights: dict[str, float] = bm25f_cfg.get("field_weights", {})
    field_b: dict[str, float] = bm25f_cfg.get("field_b", {})

    unique_terms = list(dict.fromkeys(query_tokens))
    scores: dict[str, float] = {}

    for term in unique_terms:
        entries = postings.get(term)
        if not entries:
            continue
        df = int(doc_freq.get(term, len(entries)))
        idf = math.log(1.0 + (total_docs - df + 0.5) / (df + 0.5))
        for entry in entries:
            lot_id = str(entry["lot_id"])
            doc = documents.get(lot_id)
            if doc is None:
                continue
            doc_fl = doc.get("field_lengths", {})
            pseudo_tf = 0.0
            for field_name, tf in entry["field_tf"].items():
                weight = float(field_weights.get(field_name, 1.0))
                b_val = float(field_b.get(field_name, 0.5))
                avg_len = max(float(avg_fl.get(field_name, 1.0)), 1e-6)
                cur_len = float(doc_fl.get(field_name, 0))
                denom = (1.0 - b_val) + b_val * (cur_len / avg_len)
                pseudo_tf += weight * (float(tf) / max(denom, 1e-6))
            term_score = idf * (pseudo_tf * (k1 + 1.0)) / (pseudo_tf + k1)
            scores[lot_id] = scores.get(lot_id, 0.0) + term_score

    return {lot_id: round(val, 8) for lot_id, val in scores.items()}


def _rank_positions(score_map: dict[str, float]) -> dict[str, int]:
    """按严格单调降序分配 1-based 名次，平分按 lot_id 字典序确定性打破。"""
    ordered = sorted(score_map.items(), key=lambda kv: (-kv[1], kv[0]))
    ranks: dict[str, int] = {}
    prev_val: float | None = None
    cur_rank = 0
    for idx, (lot_id, val) in enumerate(ordered, start=1):
        if prev_val is None or abs(val - prev_val) > 1e-12:
            cur_rank = idx
            prev_val = val
        ranks[lot_id] = cur_rank
    return ranks


def _quantile_scores_from_ranks(ranks: dict[str, int]) -> dict[str, float]:
    """将名次映射至尺度无关的 [0, 1] 分位数得分（缩放正系数不改变名次与分位）。"""
    n = len(ranks)
    if n == 0:
        return {}
    if n == 1:
        only_key = next(iter(ranks))
        return {only_key: 1.0}
    return {lot_id: (n - rank) / float(n - 1) for lot_id, rank in ranks.items()}


def fuse_heterogeneous_scores(
    bm25_scores: dict[str, float],
    vector_scores: dict[str, float],
    bm25_weight: float = 0.62,
    vector_weight: float = 0.38,
    rrf_k: int = 30,
) -> dict[str, float]:
    """对异构尺度的 BM25F 分与属性余弦分执行尺度不变的分位数 + RRF 融合（TRAP-50）。

    只要缩放因子为正数，无论将哪一路分数整体放大 1000 倍还是缩小 1000 倍，
    各候选在每路内的相对名次和分位数完全不变，从而保证最终融合排序严格不变。
    """
    candidates = sorted(set(bm25_scores.keys()) | set(vector_scores.keys()))
    if not candidates:
        return {}

    complete_bm25 = {lid: float(bm25_scores.get(lid, 0.0)) for lid in candidates}
    complete_vec = {lid: float(vector_scores.get(lid, 0.0)) for lid in candidates}

    bm25_ranks = _rank_positions(complete_bm25)
    vec_ranks = _rank_positions(complete_vec)

    bm25_quant = _quantile_scores_from_ranks(bm25_ranks)
    vec_quant = _quantile_scores_from_ranks(vec_ranks)

    k_const = max(1, int(rrf_k))
    w_sum = max(bm25_weight + vector_weight, 1e-9)
    wb = bm25_weight / w_sum
    wv = vector_weight / w_sum

    fused: dict[str, float] = {}
    for lid in candidates:
        rrf_component = wb * (1.0 / (k_const + bm25_ranks[lid])) + wv * (1.0 / (k_const + vec_ranks[lid]))
        quant_component = wb * bm25_quant[lid] + wv * vec_quant[lid]
        fused[lid] = round(0.5 * quant_component + 0.5 * (rrf_component * (k_const + 1.0)), 8)
    return fused


def _strict_ordinal_ranks(
    score_map: dict[str, float],
    admitted: set[str] | frozenset[str] | None = None,
) -> dict[str, int]:
    """在通道**实际召回**的候选内按分数严格降序分配 1-based 名次，平分按 lot_id 确定性打破。"""
    if admitted is None:
        admitted = set(score_map.keys())
    ordered = sorted(
        (str(lid), float(score_map.get(lid, 0.0))) for lid in admitted
    )
    ordered.sort(key=lambda kv: (-kv[1], kv[0]))
    return {lid: idx for idx, (lid, _) in enumerate(ordered, start=1)}


def _channel_quantiles(ranks: dict[str, int], size: int) -> dict[str, float]:
    """严格名次映射到 [0,1] 分位数；单候选通道直接给 1.0。"""
    if size <= 0:
        return {}
    if size == 1:
        return {lid: 1.0 for lid in ranks}
    return {lid: (size - rank) / float(size - 1) for lid, rank in ranks.items()}


def fuse_recall_channels(
    bm25_scores: dict[str, float],
    vector_scores: dict[str, float],
    bm25_admitted: set[str],
    vector_admitted: set[str],
    bm25_weight: float = 0.62,
    vector_weight: float = 0.38,
    rrf_k: int = 30,
) -> dict[str, float]:
    """多路独立召回后的通道感知分位数 + RRF 融合（TRAP-55 守卫）。

    与 :func:`fuse_heterogeneous_scores` 的关键差异：候选来自两条**独立召回通道**
    （倒排命中集 ∪ 属性向量独立召回集），某候选未被某通道召回时，该通道的分位与
    RRF 贡献严格记 0，而不是用 0 分参与平分名次。由此得到结构性首位守卫：

    * 仅由向量通道召回的候选，融合分上界为 ``vector_weight``（默认 0.38）；
    * 任一倒排通道命中（BM25 严格为正）的候选至少获得倒排通道贡献，BM25 第一名
      的融合分下界为 ``bm25_weight``（默认 0.62）。

    因此放开向量独立召回补齐俗称/属性漏召时，无关向量候选（尤其是已被温控/危化
    硬闸门挡在池外的危化品）不可能把强字面命中挤下首位。融合仍只依赖通道内名次，
    对任意正的分数缩放保持排序不变（TRAP-50）。
    """
    candidates = sorted(set(bm25_scores.keys()) | set(vector_scores.keys()))
    if not candidates:
        return {}

    bm_ranks = _strict_ordinal_ranks(bm25_scores, bm25_admitted)
    vec_ranks = _strict_ordinal_ranks(vector_scores, vector_admitted)
    bm_quant = _channel_quantiles(bm_ranks, len(bm_ranks))
    vec_quant = _channel_quantiles(vec_ranks, len(vec_ranks))

    k_const = max(1, int(rrf_k))
    w_sum = max(float(bm25_weight) + float(vector_weight), 1e-9)
    wb = float(bm25_weight) / w_sum
    wv = float(vector_weight) / w_sum

    fused: dict[str, float] = {}
    for lid in candidates:
        qb = bm_quant.get(lid, 0.0)
        qv = vec_quant.get(lid, 0.0)
        bm_rank = bm_ranks.get(lid)
        vec_rank = vec_ranks.get(lid)
        rrf_bm = 1.0 / (k_const + bm_rank) if bm_rank is not None else 0.0
        rrf_vec = 1.0 / (k_const + vec_rank) if vec_rank is not None else 0.0
        quant_component = wb * qb + wv * qv
        rrf_component = wb * rrf_bm + wv * rrf_vec
        fused[lid] = round(
            0.5 * quant_component + 0.5 * (rrf_component * (k_const + 1.0)),
            8,
        )
    return fused


def empty_code_from_suppressions(
    suppressed_tombstone: int,
    suppressed_expiry: int,
) -> EmptyStateCode:
    """按 TRAP-43 既有优先级从闸门计数推导显式空态码（属性过滤不产生新空态码）。"""
    if suppressed_tombstone > 0 and suppressed_expiry == 0:
        return EmptyStateCode.EMPTY_POST_RECALL
    if suppressed_expiry > 0 and suppressed_tombstone == 0:
        return EmptyStateCode.EMPTY_EXPIRED_WINDOW
    if suppressed_tombstone > 0:
        return EmptyStateCode.EMPTY_POST_RECALL
    return EmptyStateCode.EMPTY_NO_MATCH


@dataclass(frozen=True)
class PageRanking:
    """单页检索的完整排序结果与分页续查边界（TRAP-56/57）。"""

    empty_code: EmptyStateCode
    hits: tuple[SearchHit, ...]
    suppressed_tombstone: int
    suppressed_expiry: int
    suppressed_attribute: int
    total_matching: int
    page: int
    page_size: int
    offset: int
    has_more: bool
    next_after_lot: str | None
    next_after_index: int | None
    recall_stats: dict[str, Any] = field(default_factory=dict)


def _resolve_page_size(top_k: int, page_size: int | None, limit: int | None, policy: dict[str, Any]) -> int:
    if page_size and int(page_size) > 0:
        size = int(page_size)
    elif limit and int(limit) > 0:
        size = int(limit)
    else:
        size = max(1, int(top_k))
    max_size = int(policy.get("pagination", {}).get("max_page_size", 200) or 200)
    return max(1, min(size, max(1, max_size)))


def compute_safe_ir_metrics(
    ranked_lot_ids: list[str],
    relevant_lot_ids: set[str],
    top_k: int,
) -> EvaluationMetrics:
    """计算 Precision@K / Recall@K / NDCG@K / MRR，空命中或空相关集防 0/0 崩溃（TRAP-43）。"""
    k = max(0, int(top_k))
    rel_count = len(relevant_lot_ids)
    if k == 0 or not ranked_lot_ids or rel_count == 0:
        if not ranked_lot_ids and rel_count == 0:
            reason = "EMPTY_HITS_AND_EMPTY_RELEVANT_SET"
        elif not ranked_lot_ids:
            reason = "EMPTY_RESULT_SET"
        elif rel_count == 0:
            reason = "EMPTY_RELEVANT_SET"
        else:
            reason = "ZERO_TOP_K"
        return EvaluationMetrics(
            precision_at_k=0.0,
            recall_at_k=0.0,
            ndcg_at_k=0.0,
            mrr=0.0,
            evaluated_k=k,
            relevant_count=rel_count,
            undefined_reason=reason,
        )

    window = ranked_lot_ids[:k]
    hits = [1 if lid in relevant_lot_ids else 0 for lid in window]
    hit_sum = sum(hits)
    precision = hit_sum / float(len(window))
    recall = hit_sum / float(rel_count)

    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(hits, start=1) if rel > 0)
    ideal_hits = min(rel_count, len(window))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg = (dcg / idcg) if idcg > 0.0 else 0.0

    mrr = 0.0
    for idx, rel in enumerate(hits, start=1):
        if rel > 0:
            mrr = 1.0 / float(idx)
            break

    return EvaluationMetrics(
        precision_at_k=round(precision, 6),
        recall_at_k=round(recall, 6),
        ndcg_at_k=round(ndcg, 6),
        mrr=round(mrr, 6),
        evaluated_k=len(window),
        relevant_count=rel_count,
        undefined_reason=None,
    )


def rank_query_page(
    snapshot: dict[str, Any],
    query_tokens: list[str],
    query_vector: tuple[float, ...] | None,
    query_epoch_sec: int,
    active_tombstone_lots: set[str],
    policy: dict[str, Any],
    *,
    top_k: int = 5,
    min_purity_pct: float | None = None,
    required_grade: str | None = None,
    temp_min_c: float | None = None,
    temp_max_c: float | None = None,
    min_hazard_level: int | None = None,
    max_hazard_level: int | None = None,
    bm25_scale: float = 1.0,
    vector_scale: float = 1.0,
    page: int = 1,
    page_size: int | None = None,
    offset: int | None = None,
    limit: int | None = None,
    cursor_resume_index: int | None = None,
    cursor_after_lot: str | None = None,
) -> PageRanking:
    """在指定世代快照上执行多路独立召回、硬约束过滤、守卫融合与单页切片。

    召回池不再被倒排命中卡死（TRAP-55）：

    * 倒排通道产出 BM25F 命中集 ``lexical_spine``；
    * 当请求携带显式属性向量（``attribute_profile``/``preferred_vector`` 或由温控/
      危化约束合成的锚向量）时，属性向量通道在**全量文档**上独立扫描，按余弦门槛
      产出向量召回集，与倒排集取并集；倒排无字面重合时向量通道仍独立产出合规候选；
    * 墓碑、半开有效期、纯度、规格、温控区间、危化等级上限作为统一硬闸门在召回
      并集上生效（TRAP-56），任一通道都不能绕过；
    * 融合采用通道感知分位数/RRF + 首位守卫，向量-only 候选无法把强字面命中挤下
      首位；
    * 分页支持 offset/page 切片与游标单向续查；游标模式沿不可变基序前进并实时
      过闸门，保障切代/撤单并发下不重复、不漏出（TRAP-57）。
    """
    documents: dict[str, dict[str, Any]] = snapshot.get("documents", {})
    page_no = max(1, int(page or 1))
    size = _resolve_page_size(top_k, page_size, limit, policy)
    offset_echo = max(0, int(offset)) if offset is not None else (page_no - 1) * size
    empty_page = PageRanking(
        empty_code=EmptyStateCode.EMPTY_NO_MATCH,
        hits=(),
        suppressed_tombstone=0,
        suppressed_expiry=0,
        suppressed_attribute=0,
        total_matching=0,
        page=page_no,
        page_size=size,
        offset=offset_echo,
        has_more=False,
        next_after_lot=None,
        next_after_index=None,
        recall_stats={},
    )
    if not documents:
        return empty_page

    raw_bm25 = compute_bm25f_scores(snapshot, query_tokens, policy.get("bm25f", {}))
    fusion_cfg = policy.get("fusion", {})
    recall_cfg = policy.get("recall", {})
    vector_independent_enabled = bool(recall_cfg.get("vector_independent_enabled", True))
    min_cosine = float(recall_cfg.get("vector_recall_min_cosine", 0.35))

    # 无显式属性意图时，DEFAULT_PREFERENCE_VECTOR 仅用于倒排候选的融合重排
    # （保持 TRAP-50 既有行为），不驱动向量通道独立召回，避免对纯文本查询虚构候选。
    anchor_vec = query_vector if query_vector is not None else DEFAULT_PREFERENCE_VECTOR
    vector_recall_active = vector_independent_enabled and query_vector is not None

    cos_map: dict[str, float] = {
        lot_id: cosine_similarity(doc.get("attribute_vector", ()), anchor_vec)
        for lot_id, doc in documents.items()
    }

    # ---- 两路独立召回的候选脊柱（闸门之前）---------------------------------
    if query_tokens:
        lexical_spine: set[str] = {str(lid) for lid in raw_bm25.keys()}
    else:
        # 空查询沿用既有语义：全量文档进入宽候选池（BM25 分为 0，融合退化为向量序）。
        lexical_spine = set(documents.keys())

    if vector_recall_active:
        vector_admit_all = {lid for lid, cos_val in cos_map.items() if cos_val >= min_cosine}
        spine = lexical_spine | vector_admit_all
    else:
        vector_admit_all = set()
        spine = set(lexical_spine)

    # ---- 统一硬合规闸门：墓碑 / 半开有效期 / 纯度 / 规格 / 温控区间 / 危化上限 ----
    suppressed_tombstone = 0
    suppressed_expiry = 0
    suppressed_attribute = 0
    gate_passed: set[str] = set()
    for lot_id in sorted(spine):
        doc = documents[lot_id]
        if lot_id in active_tombstone_lots:
            suppressed_tombstone += 1
            continue
        start_sec = int(doc["start_epoch_sec"])
        end_sec = int(doc["end_epoch_sec"])
        if not (start_sec <= query_epoch_sec < end_sec):
            suppressed_expiry += 1
            continue
        if min_purity_pct is not None and float(doc["purity_pct"]) < float(min_purity_pct):
            suppressed_attribute += 1
            continue
        if required_grade is not None and str(doc["grade"]).upper() != str(required_grade).strip().upper():
            suppressed_attribute += 1
            continue
        storage_temp = float(doc.get("storage_temp_c", 20.0))
        if temp_min_c is not None and storage_temp < float(temp_min_c):
            suppressed_attribute += 1
            continue
        if temp_max_c is not None and storage_temp > float(temp_max_c):
            suppressed_attribute += 1
            continue
        hazard_level = int(doc.get("hazard_level", 0))
        if min_hazard_level is not None and hazard_level < int(min_hazard_level):
            suppressed_attribute += 1
            continue
        if max_hazard_level is not None and hazard_level > int(max_hazard_level):
            suppressed_attribute += 1
            continue
        gate_passed.add(lot_id)

    if not gate_passed:
        return PageRanking(
            empty_code=empty_code_from_suppressions(suppressed_tombstone, suppressed_expiry),
            hits=(),
            suppressed_tombstone=suppressed_tombstone,
            suppressed_expiry=suppressed_expiry,
            suppressed_attribute=suppressed_attribute,
            total_matching=0,
            page=page_no,
            page_size=size,
            offset=offset_echo,
            has_more=False,
            next_after_lot=None,
            next_after_index=None,
            recall_stats={
                "lexical_candidate_count": len(lexical_spine),
                "vector_recall_active": vector_recall_active,
                "vector_admitted_count": len(vector_admit_all),
                "spine_candidate_count": len(spine),
                "eligible_count": 0,
            },
        )

    # ---- 通道打分与守卫融合（在完整脊柱上定序，保证游标基序稳定）--------------
    scale_b = float(bm25_scale) if float(bm25_scale) > 0 else 1.0
    scale_v = float(vector_scale) if float(vector_scale) > 0 else 1.0
    bm_map = {lid: float(raw_bm25.get(lid, 0.0)) * scale_b for lid in spine}
    vec_map = {lid: cos_map[lid] * scale_v for lid in spine}
    raw_cos_map = {lid: round(cos_map[lid], 6) for lid in spine}

    bm_admitted = {lid for lid in spine if float(raw_bm25.get(lid, 0.0)) > 0.0}
    if vector_recall_active:
        vec_admitted = {lid for lid in spine if cos_map[lid] >= min_cosine}
    else:
        # 纯文本查询：向量通道对全部倒排候选做融合重排（与历史行为一致）。
        vec_admitted = set(spine)

    fused_map = fuse_recall_channels(
        bm25_scores=bm_map,
        vector_scores=vec_map,
        bm25_admitted=bm_admitted,
        vector_admitted=vec_admitted,
        bm25_weight=float(fusion_cfg.get("bm25_weight", 0.62)),
        vector_weight=float(fusion_cfg.get("vector_weight", 0.38)),
        rrf_k=int(fusion_cfg.get("rrf_k", 30)),
    )

    base_order = sorted(spine, key=lambda lid: (-fused_map[lid], lid))
    visible_order = [lid for lid in base_order if lid in gate_passed]

    # ---- 分页切片 / 游标单向续查 -------------------------------------------
    cursor_mode = cursor_resume_index is not None or cursor_after_lot is not None
    if cursor_mode:
        if cursor_after_lot is not None and cursor_after_lot in base_order:
            start_idx = base_order.index(str(cursor_after_lot)) + 1
        elif cursor_resume_index is not None:
            start_idx = max(0, int(cursor_resume_index))
        else:
            start_idx = 0
        start_idx = max(0, min(start_idx, len(base_order)))
        page_ids: list[str] = []
        last_base_idx: int | None = None
        for idx in range(start_idx, len(base_order)):
            lid = base_order[idx]
            if lid not in gate_passed:
                continue
            page_ids.append(lid)
            last_base_idx = idx
            if len(page_ids) >= size:
                break
        offset_echo = start_idx
        has_more = last_base_idx is not None and any(
            base_order[j] in gate_passed for j in range(last_base_idx + 1, len(base_order))
        )
        next_after_index = last_base_idx if has_more else None
        next_after_lot = page_ids[-1] if has_more and page_ids else None
    else:
        if offset is not None:
            start = max(0, int(offset))
        else:
            start = (page_no - 1) * size
        page_ids = visible_order[start : start + size]
        offset_echo = start
        has_more = start + len(page_ids) < len(visible_order)
        if page_ids and has_more:
            next_after_index = base_order.index(page_ids[-1])
            next_after_lot = page_ids[-1]
        else:
            next_after_index = None
            next_after_lot = None

    # ---- 构造命中与页内稳定 softmax 概率 ------------------------------------
    tau = float(fusion_cfg.get("softmax_temperature", 0.12))
    probs = stable_softmax([fused_map[lid] for lid in page_ids], temperature=tau)
    hits: list[SearchHit] = []
    for idx, (lot_id, prob) in enumerate(zip(page_ids, probs), start=1):
        doc = documents[lot_id]
        hits.append(
            SearchHit(
                rank=idx,
                lot_id=lot_id,
                reagent_code=str(doc["reagent_code"]),
                cas_no=str(doc["cas_no"]),
                reagent_name=str(doc["reagent_name"]),
                grade=str(doc["grade"]),
                purity_pct=float(doc["purity_pct"]),
                supplier=str(doc["supplier"]),
                valid_from=str(doc["valid_from"]),
                valid_until=str(doc["valid_until"]),
                bm25_score=round(float(raw_bm25.get(lot_id, 0.0)), 6),
                vector_cosine=raw_cos_map.get(lot_id, 0.0),
                fused_score=fused_map[lot_id],
                softmax_prob=prob,
            )
        )

    recall_stats = {
        "query_token_count": len(query_tokens),
        "lexical_candidate_count": len(lexical_spine),
        "vector_recall_active": vector_recall_active,
        "vector_recall_min_cosine": (min_cosine if vector_recall_active else None),
        "vector_admitted_count": len(vector_admit_all),
        "spine_candidate_count": len(spine),
        "eligible_count": len(visible_order),
        "page_returned": len(hits),
    }

    return PageRanking(
        empty_code=EmptyStateCode.OK,
        hits=tuple(hits),
        suppressed_tombstone=suppressed_tombstone,
        suppressed_expiry=suppressed_expiry,
        suppressed_attribute=suppressed_attribute,
        total_matching=len(visible_order),
        page=page_no,
        page_size=size,
        offset=offset_echo,
        has_more=has_more,
        next_after_lot=next_after_lot,
        next_after_index=next_after_index,
        recall_stats=recall_stats,
    )


def rank_candidates_for_query(
    snapshot: dict[str, Any],
    query_tokens: list[str],
    query_vector: tuple[float, ...] | None,
    query_epoch_sec: int,
    active_tombstone_lots: set[str],
    policy: dict[str, Any],
    top_k: int,
    min_purity_pct: float | None = None,
    required_grade: str | None = None,
    bm25_scale: float = 1.0,
    vector_scale: float = 1.0,
) -> tuple[EmptyStateCode, tuple[SearchHit, ...], int, int]:
    """旧版四元组入口的兼容包装：默认首页 ``top_k``，保持历史检索链行为。"""
    ranking = rank_query_page(
        snapshot=snapshot,
        query_tokens=query_tokens,
        query_vector=query_vector,
        query_epoch_sec=query_epoch_sec,
        active_tombstone_lots=active_tombstone_lots,
        policy=policy,
        top_k=top_k,
        min_purity_pct=min_purity_pct,
        required_grade=required_grade,
        bm25_scale=bm25_scale,
        vector_scale=vector_scale,
    )
    return (
        ranking.empty_code,
        ranking.hits,
        ranking.suppressed_tombstone,
        ranking.suppressed_expiry,
    )
