"""M6 混合多路检索执行服务门面。"""

from __future__ import annotations

from typing import Any

from reagent_index_ops.core.index_catalog import IndexCatalog, canonical_digest
from reagent_index_ops.epoch_switcher.contracts import ActiveEpochDescriptor
from reagent_index_ops.inverted_delta.service import InvertedDeltaService

from .contracts import (
    BatchSearchResponse,
    EmptyStateCode,
    EvaluationMetrics,
    SearchRequest,
    SearchResponse,
)
from .hybrid_ranker import (
    compute_safe_ir_metrics,
    fuse_heterogeneous_scores,
    parse_query_epoch_sec,
    rank_query_page,
    stable_logsumexp,
    stable_softmax,
)
from .pagination import decode_cursor, encode_cursor


class SearchExecutorService:
    """绑定激活世代与墓碑指纹的多路混合检索服务（TRAP-31/43/50/53/54/55/56/57）。"""

    def __init__(
        self,
        catalog: IndexCatalog,
        delta_service: InvertedDeltaService | None = None,
    ) -> None:
        self.catalog = catalog
        self.delta_service = delta_service or InvertedDeltaService()

    def _compute_fingerprint(self, generation_id: str | None, tombstone_digest: str, policy_digest: str) -> str:
        return canonical_digest(
            {
                "generation_id": generation_id or "NONE",
                "tombstone_digest": tombstone_digest,
                "policy_digest": policy_digest,
            }
        )[:24]

    def _resolve_cursor_pin(self, request: SearchRequest) -> tuple[str | None, int | None, str | None]:
        """解析续查游标，返回 (钉选世代, 基序恢复下标, 边界批次)。

        游标合法且与会话指纹一致、钉选世代仍存在时，跨页绑定该不可变世代；
        否则回退当前激活世代并忽略游标（损坏/过期游标不产生错误结果）。
        """
        if not request.cursor:
            return None, None, None
        view = decode_cursor(request.cursor)
        if view is None:
            return None, None, None
        expected_fp = request.paging_fingerprint()[:16]
        if view.get("f") != expected_fp:
            return None, None, None
        pinned_gen = str(view["g"])
        if self.catalog.get_generation(pinned_gen) is None:
            return None, None, None
        return pinned_gen, int(view["i"]) + 1, str(view["a"])

    def _resolve_query_vector(self, request: SearchRequest) -> tuple[float, ...] | None:
        """按优先级解析查询侧属性锚向量：显式 profile > preferred_vector > 约束合成。"""
        query_vec = self.delta_service.build_query_vector(request.attribute_profile)
        if query_vec is not None:
            return query_vec
        if request.preferred_vector is not None:
            return tuple(float(x) for x in request.preferred_vector)
        return self.delta_service.build_constraint_anchor(request.constraints())

    def execute_query(self, request: SearchRequest) -> SearchResponse:
        """在当前激活世代上执行单条检索，自动绑定世代+墓碑+策略缓存键（TRAP-54）。"""
        state = self.catalog.get_state()
        fingerprint = self._compute_fingerprint(
            state.active_generation_id, state.tombstone_digest, state.policy_digest
        )
        if not state.active_generation_id:
            metrics = compute_safe_ir_metrics([], set(request.relevant_lot_ids), request.top_k)
            return SearchResponse(
                query=request.query,
                generation_id=None,
                cache_fingerprint=fingerprint,
                cache_hit=False,
                empty_state_code=EmptyStateCode.EMPTY_NO_ACTIVE_GENERATION,
                suppressed_by_tombstone=0,
                suppressed_by_expiry=0,
                hits=(),
                metrics=metrics,
            )

        cache_enabled = bool(self.catalog.policy.get("cache", {}).get("enabled", True))
        use_cache = (
            cache_enabled
            and request.use_cache
            and abs(request.bm25_scale - 1.0) < 1e-12
            and abs(request.vector_scale - 1.0) < 1e-12
        )
        query_sig = canonical_digest(request.signature_payload())

        if use_cache:
            cached = self.catalog.get_cached_query(
                generation_id=state.active_generation_id,
                tombstone_digest=state.tombstone_digest,
                policy_digest=state.policy_digest,
                query_signature=query_sig,
            )
            if cached is not None:
                return SearchResponse.from_dict(cached, cache_hit=True)

        pinned_gen_id, cursor_resume, cursor_after = self._resolve_cursor_pin(request)
        evaluated_gen_id = pinned_gen_id or state.active_generation_id
        active_gen = self.catalog.get_generation(evaluated_gen_id)
        if active_gen is None:
            # 钉选世代被异常移除时回退激活世代；激活世代也缺失则返回无世代空态。
            active_gen = self.catalog.get_generation(state.active_generation_id)
            evaluated_gen_id = state.active_generation_id
        if active_gen is None:
            metrics = compute_safe_ir_metrics([], set(request.relevant_lot_ids), request.top_k)
            return SearchResponse(
                query=request.query,
                generation_id=state.active_generation_id,
                cache_fingerprint=fingerprint,
                cache_hit=False,
                empty_state_code=EmptyStateCode.EMPTY_NO_ACTIVE_GENERATION,
                suppressed_by_tombstone=0,
                suppressed_by_expiry=0,
                hits=(),
                metrics=metrics,
            )

        tombstone_lots = {str(r["lot_id"]) for r in self.catalog.list_active_tombstones()}
        response = self._evaluate_against_snapshot(
            request=request,
            generation_id=evaluated_gen_id,
            snapshot=active_gen["snapshot"],
            tombstone_lots=tombstone_lots,
            fingerprint=fingerprint,
            cursor_resume_index=cursor_resume,
            cursor_after_lot=cursor_after,
        )

        if use_cache:
            self.catalog.put_cached_query(
                generation_id=state.active_generation_id,
                tombstone_digest=state.tombstone_digest,
                policy_digest=state.policy_digest,
                query_signature=query_sig,
                response_payload=response.to_dict(),
            )
        return response

    def _evaluate_against_snapshot(
        self,
        request: SearchRequest,
        generation_id: str,
        snapshot: dict[str, Any],
        tombstone_lots: set[str],
        fingerprint: str,
        cursor_resume_index: int | None = None,
        cursor_after_lot: str | None = None,
    ) -> SearchResponse:
        query_tokens = self.delta_service.tokenize_query(request.query)
        # 查询期俗称/缩写扩展（仅作用于检索词项，不改变索引分词与世代摘要）
        query_tokens = self.delta_service.expand_query_aliases(request.query, query_tokens)
        query_vec = self._resolve_query_vector(request)
        query_epoch = parse_query_epoch_sec(request.query_time)

        ranking = rank_query_page(
            snapshot=snapshot,
            query_tokens=query_tokens,
            query_vector=query_vec,
            query_epoch_sec=query_epoch,
            active_tombstone_lots=tombstone_lots,
            policy=self.catalog.policy,
            top_k=request.top_k,
            min_purity_pct=request.min_purity_pct,
            required_grade=request.required_grade,
            temp_min_c=request.temp_min_c,
            temp_max_c=request.temp_max_c,
            min_hazard_level=request.min_hazard_level,
            max_hazard_level=request.max_hazard_level,
            bm25_scale=request.bm25_scale,
            vector_scale=request.vector_scale,
            page=request.page,
            page_size=request.page_size,
            offset=request.offset,
            limit=request.limit,
            cursor_resume_index=cursor_resume_index,
            cursor_after_lot=cursor_after_lot,
        )
        metrics = compute_safe_ir_metrics(
            ranked_lot_ids=[hit.lot_id for hit in ranking.hits],
            relevant_lot_ids=set(request.relevant_lot_ids),
            top_k=request.top_k,
        )

        next_cursor: str | None = None
        if ranking.has_more and ranking.next_after_index is not None and ranking.next_after_lot is not None:
            next_cursor = encode_cursor(
                generation_id=generation_id,
                after_lot_id=ranking.next_after_lot,
                after_index=ranking.next_after_index,
                page_size=ranking.page_size,
                fingerprint=request.paging_fingerprint(),
            )

        return SearchResponse(
            query=request.query,
            generation_id=generation_id,
            cache_fingerprint=fingerprint,
            cache_hit=False,
            empty_state_code=ranking.empty_code,
            suppressed_by_tombstone=ranking.suppressed_tombstone,
            suppressed_by_expiry=ranking.suppressed_expiry,
            hits=ranking.hits,
            metrics=metrics,
            suppressed_by_attribute=ranking.suppressed_attribute,
            total=ranking.total_matching,
            page=ranking.page,
            page_size=ranking.page_size,
            offset=ranking.offset,
            has_more=ranking.has_more,
            cursor=request.cursor,
            next_cursor=next_cursor,
            recall=ranking.recall_stats,
        )

    def execute_batch(self, requests: list[SearchRequest]) -> BatchSearchResponse:
        """批量拼批执行检索，保证单条与拼批输出严格一致（TRAP-53 批不变性）。"""
        state = self.catalog.get_state()
        fingerprint = self._compute_fingerprint(
            state.active_generation_id, state.tombstone_digest, state.policy_digest
        )
        if not state.active_generation_id:
            empty_results = tuple(
                self.execute_query(req) for req in requests
            )
            return BatchSearchResponse(
                generation_id=None,
                cache_fingerprint=fingerprint,
                results=empty_results,
            )

        active_gen = self.catalog.get_generation(state.active_generation_id)
        if active_gen is None:
            empty_results = tuple(self.execute_query(req) for req in requests)
            return BatchSearchResponse(
                generation_id=state.active_generation_id,
                cache_fingerprint=fingerprint,
                results=empty_results,
            )

        snapshot = active_gen["snapshot"]
        tombstone_lots = {str(r["lot_id"]) for r in self.catalog.list_active_tombstones()}
        results: list[SearchResponse] = []
        for req in requests:
            resp = self._evaluate_against_snapshot(
                request=req,
                generation_id=state.active_generation_id,
                snapshot=snapshot,
                tombstone_lots=tombstone_lots,
                fingerprint=fingerprint,
            )
            results.append(resp)

        return BatchSearchResponse(
            generation_id=state.active_generation_id,
            cache_fingerprint=fingerprint,
            results=tuple(results),
        )

    def verify_epoch_alignment(self, descriptor: ActiveEpochDescriptor) -> bool:
        """校验检索服务看到的缓存指纹与 M5 切换器声明的激活世代指纹一致。"""
        state = self.catalog.get_state()
        current_fp = self._compute_fingerprint(
            state.active_generation_id, state.tombstone_digest, state.policy_digest
        )
        return (
            state.active_generation_id == descriptor.active_generation_id
            and current_fp == descriptor.cache_fingerprint
        )

    def score_softmax(self, logits: list[float], temperature: float = 1.0) -> list[float]:
        """公开数值稳定 Softmax 入口（TRAP-31）。"""
        return stable_softmax(logits, temperature=temperature)

    def score_logsumexp(self, logits: list[float], temperature: float = 1.0) -> float:
        """公开数值稳定 LogSumExp 入口（TRAP-31）。"""
        return stable_logsumexp(logits, temperature=temperature)

    def fuse_channels(
        self,
        bm25_scores: dict[str, float],
        vector_scores: dict[str, float],
    ) -> dict[str, float]:
        """公开异构多路尺度不变融合入口（TRAP-50）。"""
        fusion_cfg = self.catalog.policy.get("fusion", {})
        return fuse_heterogeneous_scores(
            bm25_scores=bm25_scores,
            vector_scores=vector_scores,
            bm25_weight=float(fusion_cfg.get("bm25_weight", 0.62)),
            vector_weight=float(fusion_cfg.get("vector_weight", 0.38)),
            rrf_k=int(fusion_cfg.get("rrf_k", 30)),
        )

    def evaluate_metrics(
        self,
        ranked_lot_ids: list[str],
        relevant_lot_ids: set[str],
        top_k: int,
    ) -> EvaluationMetrics:
        """公开空态安全检索指标计算入口（TRAP-43）。"""
        return compute_safe_ir_metrics(ranked_lot_ids, relevant_lot_ids, top_k)
