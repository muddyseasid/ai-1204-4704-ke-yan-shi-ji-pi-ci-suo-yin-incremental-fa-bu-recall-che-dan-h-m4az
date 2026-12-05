# 数据契约与接口规范（SPEC）

## 1. 试剂批次输入契约（ReagentLotInput）

每个待入库或增量更新的科研试剂批次记录采用 JSON 对象描述：

| 字段名 | 类型 | 必填 | 约束与语义 |
| --- | --- | --- | --- |
| `lot_id` | string | 是 | 全局唯一批次编号，如 `LOT-ACN-2026A` |
| `reagent_code` | string | 是 | 试剂内部编码，如 `RG-ACN-HPLC` |
| `cas_no` | string | 是 | 标准 CAS 登记号 `NNNN-NN-C`，须通过最后一位校验和验证 |
| `reagent_name` | string | 是 | 中英文化学名称与常见缩写 |
| `grade` | string | 是 | 纯度规格：`HPLC`、`LCMS`、`AR`、`GR`、`CP`、`BIO`、`ANHYDROUS` |
| `purity_pct` | float | 是 | 纯度百分比，范围 `(0.0, 100.0]`，禁止 NaN/Inf |
| `storage_temp_c` | float | 是 | 存储温度（摄氏度），范围 `[-196.0, 45.0]` |
| `hazard_level` | int | 是 | 危化品风险等级 `0..4` |
| `pack_volume_ml` | float | 是 | 单瓶包装规格（毫升或等效克数），须 `> 0` |
| `polarity_index` | float | 否 | 溶剂极性或缓冲体系指数 `[0.0, 10.2]`，默认 `5.0` |
| `supplier` | string | 是 | 生产厂家或质检供应方名称 |
| `supplier_tier` | int | 否 | 供应商质控评级 `1..3`（3 最高），默认 `2` |
| `application_tags` | list[str] | 否 | 实验应用标签，如 `["液相色谱", "流动相", "质谱"]` |
| `valid_from` | string | 是 | 生效起始时间（ISO-8601 UTC，左闭） |
| `valid_until` | string | 是 | 失效截止时间（ISO-8601 UTC，右开），必须严格大于 `valid_from` |
| `operation` | string | 否 | `UPSERT`（默认）或 `DELETE` |

## 2. 持久化表结构（SQLite WAL）

数据库默认位于 `data/reagent_index.sqlite3`，启用 `PRAGMA journal_mode=WAL` 与 `PRAGMA foreign_keys=ON`：

1. `index_state`：单例行（`state_id=1`），维护 `active_generation_id`、`lock_version`、`epoch_revision`、`tombstone_digest`、`policy_digest`、`updated_at`。
2. `index_generations`：不可变世代快照，包含 `generation_id`、`parent_generation_id`、`segment_id`、`doc_count`、`manifest_digest`、`overlaps_json`、`snapshot_json`、`created_at`。
3. `delta_segments`：增量倒排段元数据与统计摘要，包含 `segment_id`、`generation_id`、`lot_count`、`term_count`、`segment_digest`、`payload_json`、`created_at`。
4. `revocation_tombstones`：撤单墓碑表，包含 `tombstone_id`、`lot_id`、`cas_no`、`reagent_code`、`reason`、`severity`、`revoked_at`、`active`。
5. `query_cache`：检索结果缓存，主键 `cache_key` 由 `(generation_id, tombstone_digest, policy_digest, query_signature)` 计算 SHA-256 生成，世代切换或撤单后强制失效清理。
6. `snapshot_journal`：不可变链式哈希审计台账，包含 `seq_no`、`event_type`、`generation_id`、`lock_version`、`prev_hash`、`entry_hash`、`payload_json`、`recorded_at`。

## 3. HTTP API 端点契约

服务端由 `src/reagent_index_ops/server.py` 基于 `http.server.ThreadingHTTPServer` 暴露：

| 方法与路径 | 说明 | 核心请求/响应字段 |
| --- | --- | --- |
| `GET /healthz` | 进程与数据库健康检查 | `status`, `active_generation_id`, `lock_version` |
| `GET /routes` | 列出已注册 API 路由 | `routes` |
| `GET /api/generations` | 查询所有世代与当前激活状态 | `active_generation_id`, `lock_version`, `generations` |
| `POST /api/commit` | 解析批次、构建增量段并提交新世代 | 请求：`records`, `expected_lock_version`, `auto_activate`, `query_time`；响应：`generation_id`, `lock_version`, `overlaps`, `rejected_count` |
| `POST /api/revoke` | 写入紧急撤单墓碑并评估影响与回滚目标 | 请求：`lot_ids`, `reason`, `severity`, `auto_rollback`；响应：`tombstones`, `impact`, `rollback_plan`, `switch_receipt` |
| `POST /api/rollback` | 手动切换或回滚至指定目标世代 | 请求：`target_generation_id`, `reason`；响应：`previous_generation_id`, `active_generation_id`, `invalidated_cache_entries` |
| `POST /api/search` | 在当前激活世代上执行单条多路检索 | 请求：`query`, `top_k`, `query_time`, `attribute_profile`, `preferred_vector`, `min_purity`/`min_purity_pct`, `required_grade`/`grade`, `relevant_lot_ids`；属性硬约束 `temp_min_c`/`temp_max_c`（别名 `temperature_min_c`/`temperature_max_c`、`temp_range:[lo,hi]` 等）、`min_hazard_level`/`max_hazard_level`（别名 `hazard_cap` 等）；分页 `page`/`page_size`（别名 `page_num`/`per_page`/`size`）、`offset`/`limit`、`cursor`（别名 `page_token`/`next_cursor`）；响应：`empty_state_code`, `cache_hit`, `hits`, `metrics`, `total`, `page`, `page_size`, `has_more`, `next_cursor`, `recall` |
| `POST /api/search/batch` | 执行批查询不变性多条检索 | 请求：`queries`（每项与 `/api/search` 同构）；响应：`results`, `generation_id` |
| `GET /api/journal` | 查询全链路审计台账与五维一致性证明 | `entries`, `consistency_proof` |

## 4. 检索空态码与指标安全规则

- `OK`：存在至少 1 条通过有效期与墓碑过滤的有效命中。
- `EMPTY_POST_RECALL`：存在词项候选命中，但全部被撤单墓碑屏蔽，返回空列表与安全指标 `0.0`。
- `EMPTY_EXPIRED_WINDOW`：存在词项候选命中，但全部不在半开有效期 `[valid_from, valid_until)` 内。
- `EMPTY_NO_MATCH`：词项与属性条件无任何候选，返回空列表与安全指标 `0.0`。
- 评测指标（`precision_at_k`、`recall_at_k`、`ndcg_at_k`、`mrr`）在分母为 0 时统一返回 `0.0` 并附带 `undefined_reason`，绝不出现 `ZeroDivisionError` 或 `NaN`。

## 5. 多路独立召回、合规硬闸门与首位守卫（TRAP-55/56）

检索链对每个请求按以下顺序执行，且全部确定性、无跨查询状态：

1. **双路独立召回**：倒排通道产出 BM25F 命中集；当请求携带显式属性向量（`attribute_profile.vector`、`preferred_vector`）或温控/危化约束（由约束中点/边界合成锚向量）时，8 维属性余弦通道在**世代快照全量文档**上独立扫描，按策略 `recall.vector_recall_min_cosine`（默认 `0.35`）产出向量召回集。两路召回集取并集，倒排零字面命中时向量通道仍独立产出候选。纯文本且无属性意图时，默认偏好向量仅用于倒排候选的融合重排，不虚构向量候选（保持 `EMPTY_NO_MATCH` 语义）。
2. **统一合规硬闸门**：墓碑集合、半开有效期 `[valid_from, valid_until)`、`min_purity_pct`、`required_grade`、温控区间 `temp_min_c <= storage_temp_c <= temp_max_c`（两端含）、危化等级 `min_hazard_level <= hazard_level <= max_hazard_level`（两端含，域 `0..4`）在召回并集上统一过滤，**任何通道的候选都不能绕过**；非法区间（下界大于上界、危化越界、非数值）返回 HTTP 400 `BAD_REQUEST`。
3. **通道感知融合与首位守卫**：对两路实际召回集分别做严格名次分位数 + RRF 加权融合（`fuse_recall_channels`），未被某通道召回的候选在该通道的分位/RRF 贡献严格记 0。向量-only 候选的融合分上界为 `vector_weight`（默认 `0.38`），倒排第一名的融合分下界为 `bm25_weight`（默认 `0.62`），因此放开向量独立召回补齐俗称/属性漏召时，无关向量候选（尤其被硬闸门拦截的危化品）不会扭曲首位。融合仅依赖通道内名次，对任意正分数缩放排序不变（TRAP-50）。
4. **查询期简称扩展**：对「氯仿→三氯甲烷/Chloroform」「酒精→乙醇/Ethanol」「MeCN→乙腈/ACN」等确定性俗称/缩写做查询词项扩展（仅查询期，不改变索引分词与世代摘要），补齐字面不重合的简称倒排漏召；扩展词与原词统一去重保序。

响应 `recall` 字段返回可观测明细：`lexical_candidate_count`、`vector_recall_active`、`vector_admitted_count`、`spine_candidate_count`、`eligible_count`、`suppressed_by_attribute`（响应顶层亦有 `suppressed_by_attribute`）。

## 6. 跨页续查与切代/撤单并发一致性（TRAP-57）

- 分页支持三种等价写法：`page`（1 基）+ `page_size`（缺省回退 `top_k`）；`offset` + `limit`；以及游标续查。首页响应在 `has_more=true` 时返回不透明 `next_cursor`（URL-safe base64 的 `RPC1.<payload>`，内含钉选世代 `generation_id`、稳定排序基序边界下标、页大小与会话指纹），同时冗余返回 `page_token`/`next_page_token` 别名。
- 游标续查时服务端**钉住首页所绑定的不可变索引世代快照**（`index_generations` 全量保留），沿该世代确定性排序基序单向前进；每次续查仍读取**最新激活墓碑集合**做实时过滤。由此在续查期间发生切代（提交/切换/回滚激活指针变化）或紧急撤单（追加墓碑）时：
  - 已发批次在整个游标会话的并集中至多出现一次（基序单向、边界游标推进）；
  - 已撤批次在撤单后的任何续查页与新鲜检索中均不漏出（墓碑实时生效，且缓存键含 `tombstone_digest`，撤单即失效重算，TRAP-54）；
  - 切代不改变游标会话的快照基底，新世代批次不会串入旧会话。
- 无游标 的 `page/offset` 分页在同一世代内对「仅追加删除（撤单/过滤）」同样保证不重复（秩位置只左移、后续页窗口起点单调右移）；跨世代重排场景请使用 `next_cursor` 续查以获得钉选保证。
- 分页参数与全部过滤条件进入查询缓存签名（`signature_payload`），不同页/不同约束互不串缓存；缓存仅在 `bm25_scale=vector_scale=1.0` 时启用。
