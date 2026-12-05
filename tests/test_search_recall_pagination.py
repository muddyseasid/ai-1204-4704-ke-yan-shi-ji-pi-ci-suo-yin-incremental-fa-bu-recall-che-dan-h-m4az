"""检索链增强验收测试（TRAP-55/56/57）。

覆盖任务陈述的验收点，全部经由**现有检索入口**（``dispatch_request`` 的
``POST /api/search`` 与真实 ThreadingHTTPServer，以及 CLI search）验收：

* 按简称/无字面重合查询时，倒排零命中，属性向量通道独立产出合规候选（TRAP-55）；
* 放开向量独立召回后，通道感知融合守卫保证无关向量候选（尤其危化品）不扭曲首位；
* 温控区间与危化等级上限在检索链实质生效，任何通道候选都不能绕过（TRAP-56）；
* 跨页游标续查与切代/撤单并发时，已发批次不重复、已撤批次不漏出（TRAP-57）。
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

from reagent_index_ops.cli import ReagentIndexRuntime, main as cli_main
from reagent_index_ops.search_executor.contracts import SearchRequest
from reagent_index_ops.search_executor.hybrid_ranker import fuse_recall_channels
from reagent_index_ops.server import create_http_server, dispatch_request


def cas_for(seed: int) -> str:
    """按 CAS 标准校验和生成合法且互不相同的 CAS 号。"""
    first = 10000 + seed
    second = (seed % 90) + 10
    body = f"{first}{second:02d}"
    check = sum((idx + 1) * int(ch) for idx, ch in enumerate(reversed(body))) % 10
    return f"{first}-{second:02d}-{check}"


def build_acceptance_records() -> list[dict]:
    """构造冷链合规集 + 常温高危/越温/冷链危化干扰集的验收夹具。"""
    records: list[dict] = []
    temps = [4, 2, 8, 5, 3, 6, 7, 4, 2, 8, 5, 6]
    hazards = [0, 1, 1, 0, 2, 1, 0, 2, 1, 0, 1, 2]
    grades = ["BIO", "HPLC", "BIO", "GR", "HPLC", "BIO", "LCMS", "AR", "BIO", "HPLC", "GR", "BIO"]
    for i in range(12):
        records.append(
            {
                "lot_id": f"LOT-COLD-{i + 1:02d}",
                "reagent_code": f"RG-COLD-{i + 1:02d}",
                "cas_no": cas_for(1000 + i),
                # LOT-COLD-01 带唯一字面锚点，用于首位守卫验收
                "reagent_name": (
                    f"冷链保存蛋白试剂 型号{i + 1:02d} ColdChain Protein Reagent {i + 1:02d}"
                    + (" 守卫靶点 GUARDANCHOR-55" if i == 0 else "")
                ),
                "grade": grades[i],
                "purity_pct": 99.0 + (i % 9) * 0.1,
                "storage_temp_c": temps[i],
                "hazard_level": hazards[i],
                "pack_volume_ml": 250 + i * 50,
                "polarity_index": 5.5 + (i % 5) * 0.4,
                "supplier": "冷链生物供应",
                "supplier_tier": 3 if i % 3 else 2,
                "application_tags": ["冷链", "2-8度冷藏", "蛋白制剂", f"批次验收{i + 1:02d}"],
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_until": "2027-01-01T00:00:00Z",
            }
        )
    for i in range(4):  # 常温高危危化品：危化上限必须挡掉
        records.append(
            {
                "lot_id": f"LOT-HAZ-{i + 1:02d}",
                "reagent_code": f"RG-HAZ-{i + 1:02d}",
                "cas_no": cas_for(2000 + i),
                "reagent_name": f"剧毒强腐蚀危化品 {i + 1:02d} Hazardous Chemical {i + 1:02d}",
                "grade": "ANHYDROUS",
                "purity_pct": 99.5,
                "storage_temp_c": 20.0 + i,
                "hazard_level": 4,
                "pack_volume_ml": 1000.0,
                "polarity_index": 3.0 + i,
                "supplier": "高危化工厂",
                "supplier_tier": 1,
                "application_tags": ["有机合成", "强腐蚀", "易燃"],
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_until": "2027-01-01T00:00:00Z",
            }
        )
    for i in range(2):  # 常温低危：温控区间必须挡掉
        records.append(
            {
                "lot_id": f"LOT-WARM-{i + 1:02d}",
                "reagent_code": f"RG-WARM-{i + 1:02d}",
                "cas_no": cas_for(3000 + i),
                "reagent_name": f"常温缓冲盐试剂 {i + 1:02d} RoomTemp Buffer",
                "grade": "AR",
                "purity_pct": 99.2,
                "storage_temp_c": 25.0,
                "hazard_level": 0,
                "pack_volume_ml": 500.0,
                "polarity_index": 8.0,
                "supplier": "常温试剂厂",
                "supplier_tier": 2,
                "application_tags": ["缓冲液", "常温保存"],
                "valid_from": "2026-01-01T00:00:00Z",
                "valid_until": "2027-01-01T00:00:00Z",
            }
        )
    # 冷链温度但危化 4 级：向量可能高相似，必须被危化上限硬闸门剔除
    records.append(
        {
            "lot_id": "LOT-COLD-HAZ-01",
            "reagent_code": "RG-COLD-HAZ-01",
            "cas_no": cas_for(4001),
            "reagent_name": "低温高危氧化剂 冷链危化品 Cold Hazard Oxidizer",
            "grade": "ANHYDROUS",
            "purity_pct": 98.8,
            "storage_temp_c": 4.0,
            "hazard_level": 4,
            "pack_volume_ml": 200.0,
            "polarity_index": 6.2,
            "supplier": "高危化工厂",
            "supplier_tier": 1,
            "application_tags": ["低温", "强氧化", "危化品"],
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_until": "2027-01-01T00:00:00Z",
        }
    )
    return records


NO_LITERAL_QUERY = "珎瑯玬翀 某种未收录俗称 XZQ-NO-LITERAL-7781"
COLD_CONSTRAINTS = {
    "temp_min_c": 2,
    "temp_max_c": 8,
    "max_hazard_level": 2,
}


class SearchRecallPaginationAcceptanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reagent_accept_")
        self.db_path = Path(self._tmp.name) / "accept.sqlite3"
        self.runtime = ReagentIndexRuntime(self.db_path)
        code, commit = dispatch_request(
            "POST",
            "/api/commit",
            json.dumps(
                {
                    "records": build_acceptance_records(),
                    "expected_lock_version": 0,
                    "batch_name": "cold-chain-acceptance-fixture",
                    "query_time": "2026-06-15T00:00:00Z",
                }
            ).encode("utf-8"),
            self.runtime,
        )
        self.assertEqual(code, 200, commit)
        self.assertEqual(commit["ingestion"]["rejected_count"], 0, commit["ingestion"])
        self.assertEqual(commit["commit_receipt"]["generation_id"], "GEN-0001")
        self.snapshot = self.runtime.catalog.get_generation("GEN-0001")["snapshot"]

    def tearDown(self) -> None:
        self.runtime.close()
        self._tmp.cleanup()

    def search(self, payload: dict) -> dict:
        code, data = dispatch_request(
            "POST", "/api/search", json.dumps(payload).encode("utf-8"), self.runtime
        )
        self.assertEqual(code, 200, data)
        return data

    def assert_hits_comply(self, response: dict, constraints: dict) -> None:
        """所有命中必须实质满足温控区间与危化上限（直接核对世代快照文档）。"""
        gen_id = response["generation_id"]
        docs = self.runtime.catalog.get_generation(gen_id)["snapshot"]["documents"]
        t_min = constraints.get("temp_min_c")
        t_max = constraints.get("temp_max_c")
        h_max = constraints.get("max_hazard_level")
        for hit in response["hits"]:
            doc = docs[hit["lot_id"]]
            if t_min is not None:
                self.assertGreaterEqual(doc["storage_temp_c"], float(t_min))
            if t_max is not None:
                self.assertLessEqual(doc["storage_temp_c"], float(t_max))
            if h_max is not None:
                self.assertLessEqual(int(doc["hazard_level"]), int(h_max))

    # ---- TRAP-55/56：向量独立召回 + 硬约束实质生效 -------------------------

    def test_vector_channel_independently_recalls_when_inverted_has_no_hit(self) -> None:
        """无字面重合 + 冷链条件：倒排零命中，向量通道独立产出全部合规候选。"""
        resp = self.search(
            {
                "query": NO_LITERAL_QUERY,
                "page_size": 20,
                "query_time": "2026-06-15T00:00:00Z",
                **COLD_CONSTRAINTS,
                "use_cache": False,
            }
        )
        self.assertEqual(resp["empty_state_code"], "OK")
        self.assertGreater(len(resp["hits"]), 0)
        self.assertEqual(resp["recall"]["lexical_candidate_count"], 0)
        self.assertTrue(resp["recall"]["vector_recall_active"])
        self.assertGreaterEqual(resp["recall"]["vector_admitted_count"], 12)
        # 全部为向量-only 命中：BM25 分为 0，余弦为正
        for hit in resp["hits"]:
            self.assertEqual(hit["bm25_score"], 0.0)
            self.assertGreater(hit["vector_cosine"], 0.0)
        self.assert_hits_comply(resp, COLD_CONSTRAINTS)
        lot_ids = {h["lot_id"] for h in resp["hits"]}
        # 12 个冷链合规批次全部召回；三类干扰一个都不能漏出
        for i in range(1, 13):
            self.assertIn(f"LOT-COLD-{i:02d}", lot_ids)
        self.assertNotIn("LOT-COLD-HAZ-01", lot_ids)  # 冷链温度但危化 4 级
        self.assertNotIn("LOT-HAZ-01", lot_ids)
        self.assertNotIn("LOT-WARM-01", lot_ids)
        self.assertEqual(resp["total"], 12)

    def test_constraint_aliases_and_preferred_vector_are_honored(self) -> None:
        """HTTP 别名（temperature_max_c/hazard_cap）与 preferred_vector 同样驱动硬过滤。"""
        resp = self.search(
            {
                "query": "冷链条件别名验收",
                "temperature_min_c": 2,
                "temperature_max_c": 8,
                "hazard_cap": 1,
                "preferred_vector": [0.42, 0.30, 0.45, 0.27, 0.22, 0.26, 0.44, 0.39],
                "page_size": 20,
                "use_cache": False,
            }
        )
        self.assertEqual(resp["empty_state_code"], "OK")
        constraints = {"temp_min_c": 2, "temp_max_c": 8, "max_hazard_level": 1}
        self.assert_hits_comply(resp, constraints)
        lot_ids = {h["lot_id"] for h in resp["hits"]}
        # hazard<=1 的冷链批次共 9 个
        expected = {
            f"LOT-COLD-{i:02d}"
            for i, h in enumerate([0, 1, 1, 0, 2, 1, 0, 2, 1, 0, 1, 2], start=1)
            if h <= 1
        }
        self.assertEqual(lot_ids, expected)
        self.assertTrue(all(h["vector_cosine"] > 0 for h in resp["hits"]))

    def test_service_level_canonical_constraint_fields_filter(self) -> None:
        """直接经 SearchExecutorService + 规范字段名，约束同样在检索链生效。"""
        resp = self.runtime.searcher.execute_query(
            SearchRequest(
                query=NO_LITERAL_QUERY,
                top_k=20,
                use_cache=False,
                temp_min_c=2.0,
                temp_max_c=8.0,
                max_hazard_level=2,
            )
        )
        self.assertEqual(resp.empty_state_code.value, "OK")
        self.assertEqual(resp.total, 12)
        docs = self.snapshot["documents"]
        for hit in resp.hits:
            doc = docs[hit.lot_id]
            self.assertTrue(2.0 <= doc["storage_temp_c"] <= 8.0)
            self.assertLessEqual(doc["hazard_level"], 2)

    def test_invalid_temperature_range_returns_400(self) -> None:
        code, data = dispatch_request(
            "POST",
            "/api/search",
            json.dumps({"query": "x", "temp_min_c": 10, "temp_max_c": 2}).encode(),
            self.runtime,
        )
        self.assertEqual(code, 400)
        self.assertEqual(data["error"], "BAD_REQUEST")

    # ---- TRAP-55 守卫：向量放开但首位不被无关候选扭曲 -----------------------

    def test_guard_fusion_keeps_strong_lexical_match_at_rank_one(self) -> None:
        """唯一字面锚点命中守卫靶点；向量独立召回的其余候选不得抢占首位。"""
        resp = self.search(
            {
                "query": "GUARDANCHOR-55",
                "page_size": 10,
                **COLD_CONSTRAINTS,
                "use_cache": False,
            }
        )
        self.assertEqual(resp["empty_state_code"], "OK")
        self.assertEqual(resp["hits"][0]["lot_id"], "LOT-COLD-01")
        self.assertGreater(resp["hits"][0]["bm25_score"], 0.0)
        # 榜首融合分达到倒排通道权重下界，向量-only 候选上界为 vector_weight
        self.assertGreaterEqual(resp["hits"][0]["fused_score"], 0.62 - 1e-6)
        for hit in resp["hits"][1:]:
            if hit["bm25_score"] == 0.0:
                self.assertLessEqual(hit["fused_score"], 0.38 + 1e-6)
        self.assert_hits_comply(resp, COLD_CONSTRAINTS)

    def test_channel_aware_fusion_guard_bounds_and_scale_invariance(self) -> None:
        bm = {"LIT-A": 9.0, "LIT-B": 4.0}
        vec = {"VEC-X": 0.99, "LIT-A": 0.5, "LIT-B": 0.8}
        fused = fuse_recall_channels(
            bm25_scores=bm,
            vector_scores=vec,
            bm25_admitted=set(bm),
            vector_admitted=set(vec),
            bm25_weight=0.62,
            vector_weight=0.38,
            rrf_k=30,
        )
        order = sorted(fused, key=lambda k: (-fused[k], k))
        self.assertEqual(order[0], "LIT-A")  # BM 第一名守卫首位
        self.assertLessEqual(fused["VEC-X"], 0.38 + 1e-9)  # 向量-only 上界
        self.assertGreaterEqual(fused["LIT-A"], 0.62 - 1e-9)
        # 正缩放不改变名次
        fused_scaled = fuse_recall_channels(
            bm25_scores={k: v * 1000 for k, v in bm.items()},
            vector_scores={k: v * 0.001 for k, v in vec.items()},
            bm25_admitted=set(bm),
            vector_admitted=set(vec),
        )
        order_scaled = sorted(fused_scaled, key=lambda k: (-fused_scaled[k], k))
        self.assertEqual(order, order_scaled)

    # ---- TRAP-57：分页元数据与 offset/page 兼容 ----------------------------

    def test_page_and_offset_pagination_metadata(self) -> None:
        base = {"query": NO_LITERAL_QUERY, **COLD_CONSTRAINTS, "use_cache": False}
        p1 = self.search({**base, "page": 1, "page_size": 4})
        self.assertEqual(len(p1["hits"]), 4)
        self.assertEqual(p1["total"], 12)
        self.assertEqual(p1["page"], 1)
        self.assertEqual(p1["page_size"], 4)
        self.assertTrue(p1["has_more"])
        self.assertTrue(p1["next_cursor"])
        p2 = self.search({**base, "page": 2, "page_size": 4})
        p3 = self.search({**base, "page": 3, "page_size": 4})
        self.assertEqual(len(p2["hits"]), 4)
        self.assertEqual(len(p3["hits"]), 4)
        page_ids = [h["lot_id"] for h in p1["hits"] + p2["hits"] + p3["hits"]]
        self.assertEqual(len(page_ids), len(set(page_ids)))
        # offset/limit 与别名 per_page/page_num
        off = self.search({**base, "offset": 8, "limit": 4})
        self.assertEqual([h["lot_id"] for h in off["hits"]], [h["lot_id"] for h in p3["hits"]])
        alias_page = self.search({**base, "page_num": 1, "per_page": 4})
        self.assertEqual([h["lot_id"] for h in alias_page["hits"]], [h["lot_id"] for h in p1["hits"]])

    # ---- TRAP-57：游标跨页续查 × 切代 + 撤单并发 ----------------------------

    def test_cursor_continuation_under_epoch_switch_and_revocation(self) -> None:
        """首页后交错提交新世代并撤掉一个后续页批次：游标钉住 GEN-0001 单向续查。"""
        base = {
            "query": NO_LITERAL_QUERY,
            "page_size": 4,
            "query_time": "2026-06-15T00:00:00Z",
            **COLD_CONSTRAINTS,
            "use_cache": False,
        }
        # 先取一次完整有序清单，选定一个必然落在后续页的撤单目标（第 7 位）
        full = self.search({**base, "page_size": 200})
        full_ids = [h["lot_id"] for h in full["hits"]]
        self.assertEqual(len(full_ids), 12)
        revoke_target = full_ids[6]
        self.assertNotIn(revoke_target, full_ids[:4])

        page1 = self.search(base)
        session_ids = [h["lot_id"] for h in page1["hits"]]
        self.assertEqual(len(session_ids), 4)
        cursor = page1["next_cursor"]
        self.assertIsNotNone(cursor)

        # —— 并发/交错变更 1：提交增量世代 GEN-0002 并自动激活（切代）——
        extra_records = [
            {
                "lot_id": f"LOT-COLD-NEW-{i + 1:02d}",
                "reagent_code": f"RG-COLD-NEW-{i + 1:02d}",
                "cas_no": cas_for(5000 + i),
                "reagent_name": f"增量冷链新批次 {i + 1} Cold New Batch",
                "grade": "HPLC",
                "purity_pct": 99.9,
                "storage_temp_c": 4.0,
                "hazard_level": 1,
                "pack_volume_ml": 300.0,
                "polarity_index": 5.6,
                "supplier": "冷链生物供应",
                "supplier_tier": 3,
                "application_tags": ["冷链", "2-8度冷藏"],
                "valid_from": "2026-06-01T00:00:00Z",
                "valid_until": "2027-06-01T00:00:00Z",
            }
            for i in range(4)
        ]
        code, commit2 = dispatch_request(
            "POST",
            "/api/commit",
            json.dumps(
                {
                    "records": extra_records,
                    "expected_lock_version": 1,
                    "batch_name": "cold-delta-concurrent",
                    "query_time": "2026-06-15T00:00:00Z",
                }
            ).encode(),
            self.runtime,
        )
        self.assertEqual(code, 200, commit2)
        self.assertEqual(commit2["commit_receipt"]["generation_id"], "GEN-0002")

        # —— 并发/交错变更 2：紧急撤单后续页中的目标批次 ——
        code, revoke = dispatch_request(
            "POST",
            "/api/revoke",
            json.dumps(
                {"lot_ids": [revoke_target], "reason": "并发续查验收撤单", "auto_rollback": True}
            ).encode(),
            self.runtime,
        )
        self.assertEqual(code, 200, revoke)

        # —— 沿游标续查剩余页（此时激活世代已是 GEN-0002，墓碑已刷新）——
        post_revoke_pages: list[list[str]] = []
        page_gen_ids: list[str] = []
        while cursor:
            resp = self.search({**base, "cursor": cursor})
            page_ids = [h["lot_id"] for h in resp["hits"]]
            post_revoke_pages.append(page_ids)
            page_gen_ids.append(resp["generation_id"])
            session_ids.extend(page_ids)
            cursor = resp["next_cursor"]

        # 已发批次不重复：整个游标会话并集无重复
        self.assertEqual(len(session_ids), len(set(session_ids)), session_ids)
        # 游标钉住首页世代 GEN-0001，切代不污染本次续查
        self.assertTrue(all(g == "GEN-0001" for g in page_gen_ids), page_gen_ids)
        # 已撤批次在撤单后的任何续查页中都不漏出（且它本就不在首页）
        for page_ids in post_revoke_pages:
            self.assertNotIn(revoke_target, page_ids)
        self.assertNotIn(revoke_target, session_ids[4:])
        # 会话恰好覆盖 GEN-0001 中通过闸门的 12 个冷链批次减去被撤的 1 个
        self.assertEqual(set(session_ids), set(full_ids) - {revoke_target})

        # 新鲜检索走当前激活 GEN-0002：新批次可见、已撤批次不漏出
        fresh = self.search({**base, "page_size": 50})
        self.assertEqual(fresh["generation_id"], "GEN-0002")
        fresh_ids = {h["lot_id"] for h in fresh["hits"]}
        for i in range(1, 5):
            self.assertIn(f"LOT-COLD-NEW-{i:02d}", fresh_ids)
        self.assertNotIn(revoke_target, fresh_ids)
        self.assert_hits_comply(fresh, COLD_CONSTRAINTS)

    def test_real_http_server_threaded_pagination_and_concurrent_mutation(self) -> None:
        """真实 ThreadingHTTPServer + 多线程游标续查，同时撤单/切代，入口级验收。"""
        server = create_http_server("127.0.0.1", 0, self.runtime)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        revoke_done = threading.Event()
        revoked = "LOT-COLD-03"
        errors: list[Exception] = []

        def http_post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8"))

        def searcher_session(session_idx: int) -> None:
            try:
                payload = {
                    "query": NO_LITERAL_QUERY,
                    "page_size": 3,
                    **COLD_CONSTRAINTS,
                    "use_cache": False,
                }
                seen: list[str] = []
                cursor = None
                for _ in range(10):  # 最多 10 页保护
                    body = dict(payload)
                    if cursor:
                        body["cursor"] = cursor
                    resp = http_post("/api/search", body)
                    ids = [h["lot_id"] for h in resp["hits"]]
                    # 游标会话内不得重复
                    seen.extend(ids)
                    self.assertEqual(len(seen), len(set(seen)), f"session {session_idx} 出现重复批次")
                    # 约束在真实 HTTP 链路上持续生效（直接核对世代快照）
                    docs = self.runtime.catalog.get_generation(resp["generation_id"])["snapshot"]["documents"]
                    for lot_id in ids:
                        doc = docs[lot_id]
                        self.assertTrue(2.0 <= float(doc["storage_temp_c"]) <= 8.0)
                        self.assertLessEqual(int(doc["hazard_level"]), 2)
                    cursor = resp.get("next_cursor")
                    if not cursor:
                        break
            except Exception as exc:  # 汇总到主线程断言
                errors.append(exc)

        searcher_threads = [threading.Thread(target=searcher_session, args=(i,)) for i in range(4)]
        for t in searcher_threads:
            t.start()

        def mutator() -> None:
            try:
                # 先做一次切代提交（锁版本从健康检查读取，串行化于本变更线程）
                health = json.loads(
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=10)
                    .read()
                    .decode("utf-8")
                )
                extra = [
                    {
                        "lot_id": "LOT-COLD-HTTP-NEW-01",
                        "reagent_code": "RG-COLD-HTTP-NEW-01",
                        "cas_no": cas_for(6001),
                        "reagent_name": "HTTP 并发新增冷链批次 Cold Http New",
                        "grade": "HPLC",
                        "purity_pct": 99.9,
                        "storage_temp_c": 4.0,
                        "hazard_level": 1,
                        "pack_volume_ml": 300.0,
                        "polarity_index": 5.6,
                        "supplier": "冷链生物供应",
                        "supplier_tier": 3,
                        "application_tags": ["冷链", "2-8度冷藏"],
                        "valid_from": "2026-06-01T00:00:00Z",
                        "valid_until": "2027-06-01T00:00:00Z",
                    }
                ]
                http_post(
                    "/api/commit",
                    {
                        "records": extra,
                        "expected_lock_version": health["lock_version"],
                        "batch_name": "http-concurrent-delta",
                    },
                )
                http_post(
                    "/api/revoke",
                    {"lot_ids": [revoked], "reason": "HTTP 并发撤单验收", "auto_rollback": True},
                )
                revoke_done.set()
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                revoke_done.set()

        mutator_thread = threading.Thread(target=mutator)
        mutator_thread.start()
        mutator_thread.join(timeout=15)
        for t in searcher_threads:
            t.join(timeout=20)

        self.assertEqual(errors, [], f"并发验收出现异常：{errors!r}")
        self.assertTrue(revoke_done.is_set())
        # 撤单后新鲜检索经 HTTP 入口也不得漏出（须在关服前完成）
        fresh = http_post(
            "/api/search",
            {"query": NO_LITERAL_QUERY, "page_size": 50, **COLD_CONSTRAINTS, "use_cache": False},
        )
        self.assertNotIn(revoked, [h["lot_id"] for h in fresh["hits"]])

        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # ---- CLI 现有入口同样验收分页与约束 -------------------------------------

    def test_cli_search_supports_constraints_and_cursor_continuation(self) -> None:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "search",
                    "--db",
                    str(self.db_path),
                    "--query",
                    NO_LITERAL_QUERY,
                    "--page-size",
                    "4",
                    "--temp-min-c",
                    "2",
                    "--temp-max-c",
                    "8",
                    "--max-hazard-level",
                    "2",
                    "--query-time",
                    "2026-06-15T00:00:00Z",
                ]
            )
        self.assertEqual(rc, 0)
        page1 = json.loads(buf.getvalue())
        self.assertEqual(page1["empty_state_code"], "OK")
        self.assertEqual(len(page1["hits"]), 4)
        self.assertTrue(page1["next_cursor"])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(
                [
                    "search",
                    "--db",
                    str(self.db_path),
                    "--query",
                    NO_LITERAL_QUERY,
                    "--page-size",
                    "4",
                    "--temp-min-c",
                    "2",
                    "--temp-max-c",
                    "8",
                    "--max-hazard-level",
                    "2",
                    "--query-time",
                    "2026-06-15T00:00:00Z",
                    "--cursor",
                    page1["next_cursor"],
                ]
            )
        self.assertEqual(rc2, 0)
        page2 = json.loads(buf2.getvalue())
        ids1 = {h["lot_id"] for h in page1["hits"]}
        ids2 = {h["lot_id"] for h in page2["hits"]}
        self.assertEqual(ids1 & ids2, set())


class CommonAliasSearchEntryTests(unittest.TestCase):
    """随仓样例上的俗称/缩写经现有 /api/search 入口补齐倒排漏召。"""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="reagent_alias_")
        self.runtime = ReagentIndexRuntime(Path(self._tmp.name) / "alias.sqlite3")
        sample_dir = Path(__file__).resolve().parents[1] / "sample_data"
        base = json.loads((sample_dir / "baseline_reagent_catalog.json").read_text(encoding="utf-8"))
        base["expected_lock_version"] = 0
        code, c1 = dispatch_request(
            "POST", "/api/commit", json.dumps(base).encode("utf-8"), self.runtime
        )
        self.assertEqual(code, 200, c1)
        delta = json.loads((sample_dir / "delta_lot_changes.json").read_text(encoding="utf-8"))
        delta["expected_lock_version"] = 1
        code, c2 = dispatch_request(
            "POST", "/api/commit", json.dumps(delta).encode("utf-8"), self.runtime
        )
        self.assertEqual(code, 200, c2)

    def tearDown(self) -> None:
        self.runtime.close()
        self._tmp.cleanup()

    def _search(self, query: str) -> dict:
        code, data = dispatch_request(
            "POST",
            "/api/search",
            json.dumps({"query": query, "top_k": 5, "use_cache": False}).encode("utf-8"),
            self.runtime,
        )
        self.assertEqual(code, 200, data)
        return data

    def test_chinese_colloquial_alias_finds_canonical_lot(self) -> None:
        resp = self._search("氯仿")  # 索引中为「三氯甲烷 Chloroform」
        self.assertEqual(resp["empty_state_code"], "OK")
        self.assertEqual(resp["hits"][0]["lot_id"], "LOT-CHCL3-2026B")
        self.assertGreater(resp["hits"][0]["bm25_score"], 0.0)

    def test_english_abbreviation_alias_finds_acn_lots(self) -> None:
        resp = self._search("MeCN")  # 乙腈的另一缩写，索引字面只有 Acetonitrile/ACN
        lot_ids = [h["lot_id"] for h in resp["hits"]]
        self.assertIn("LOT-ACN-2026A", lot_ids)
        self.assertIn("LOT-ACN-2026B", lot_ids)

    def test_invented_no_match_query_still_empty(self) -> None:
        resp = self._search("不存在的化合物XYZ999")
        self.assertEqual(resp["empty_state_code"], "EMPTY_NO_MATCH")
        self.assertEqual(resp["hits"], [])


if __name__ == "__main__":
    unittest.main()
