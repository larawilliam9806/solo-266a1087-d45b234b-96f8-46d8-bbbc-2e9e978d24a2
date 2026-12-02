# Speculative Decoding Trial（投机解码试跑服务）

FastAPI + NumPy 实现的投机解码（draft–verify）试跑接口：小模型先拟一段续写，
目标模型一次 NumPy 调用批量核验多个位置；输出与目标模型逐 token 贪心解码完全一致。

在解码接口之外，本仓库新增 **`POST /v1/weight-change-analysis` 改权重前的记录
沿用判定 API**：提交一批原投机解码请求/响应与几套按 token 上下文拟改的草稿或
目标表项，即可在**不重跑解码、不动线上权重**的前提下，逐套 × 逐条判定记录是
“完整沿用 / 沿用补全 / 需重跑 / 无效”，并指出响应变化时最早受影响的轮次。
可调用示例见 `examples/` 与 `scripts/analyze_weight_changes.py`。

## 实现

### 目录结构

```
app/
  models.py     # 两套固定权重小模型 + 目标模型的批量核验
  decoding.py   # 投机解码主循环 + 贪心参照解码 + 共享的逐轮判定 decide_round
  impact.py     # 权重改动影响分析：留存记录回放、沿用分级、最早受影响轮次
  schemas.py    # 请求/响应模型（解码 + 权重改动分析）
  main.py       # FastAPI 入口与路由
scripts/generate_weights.py       # 由固定种子生成两套权重表
scripts/analyze_weight_changes.py # 分析 API 的可调用示例驱动（离线/HTTP 两种模式）
examples/
  weight_change_analysis.json     # 可直接 POST 的示例批次（3 条记录 × 8 套改表）
  call_weight_analysis.sh         # 用 curl 调用分析 API 的示例脚本
weights/        # 已生成并随仓库提交的固定权重（.npy）
tests/          # 正确性、API 与影响分析测试
Dockerfile, docker-compose.yml
```

### 两套固定权重的小模型

| 模型 | 类型 | 权重 | 说明 |
|---|---|---|---|
| `draft-bigram` | bigram 表 | `weights/draft_bigram.npy`（66） | 只看最后一个 token，自回归起草候选 |
| `target-trigram` | trigram 表 | `weights/target_trigram.npy`（66×66） | 看最后两个 token，其贪心输出即基准真值 |

- 词表：常规 token `0..63`，`EOS=64`，`BOS=65`（仅作上下文填充，不生成）。
- 权重由固定种子 `20240521` 确定性生成（`scripts/generate_weights.py`），
  已提交到 `weights/`；服务启动时若缺失会按同一种子重建（哈希不变，见下）。
- 目标表约 85% 的上下文与草稿表一致、15% 为上下文相关的“覆盖”项，
  因此草稿经常整轮命中、也会中途分歧；词表中访问频率最高的 2 个 token
  被设置为 EOS 前驱（其后必接 EOS），保证轨迹能以较高概率自然终止。

### 每轮流程（`speculative_decode`）

1. **起草**：草稿模型自回归生成至多 `max_positions_per_round`（γ）个候选
   （受剩余长度预算约束；草稿若产出 EOS 则提前停止）。
2. **批量核验**：目标模型用**一次** NumPy 向量化调用
   （`TargetModel.batch_next`，对 trigram 表做一次花式索引）算出
   `k+1` 个位置的预测。位置 `i` 的预测只依赖已确认前缀和该位置之前的候选
   （`tests/test_decoding.py::test_verification_is_causal` 强制该性质）。
3. **接受/纠正**：保留首个不一致位置之前的吻合 token，接上目标模型在该位置
   的预测，丢弃后续候选；若全部吻合，则额外“白捡”目标模型的下一个预测
   （bonus token，不超长度上限时）。
4. 从已确认序列继续下一轮；遇 EOS 或达到长度上限即停。

由于每个发出的 token 都是目标模型在给定前缀下的贪心预测，
输出与目标模型逐 token 贪心解码**逐 token 一致**（测试强制，见下）。

### 指标口径

- `num_target_model_calls`：目标模型调用次数 = 轮数 R。
- `total_verified_positions`：实际核验的位置总数 = 各轮候选位置数之和
  （每轮 ≤ γ，可能因长度预算或草稿提前出 EOS 而更少）。
- 对比贪心解码（N 个 token 需 N 次调用、算 N 个位置）：
  - 少调模型：`N - R` 次；
  - 多算位置：`total_verified_positions + R - N`
    （每轮目标模型实际算 `k+1` 个位置：被否决的候选与被丢弃的 bonus 位置即浪费）。

## 运行

### 本地

```bash
pip install -r requirements.txt
python scripts/generate_weights.py   # 权重已随仓库提交，此步可选
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Docker Compose

```bash
docker compose up --build
# 服务监听 http://127.0.0.1:8000 ，文档见 /docs
```

compose 服务通过 `WEIGHTS_DIR=/srv/weights` 指向镜像内提交的权重，
并配置了 `/health` 健康检查。启动后即可调用新增的分析 API（示例见上一节）：

```bash
./examples/call_weight_analysis.sh | python3 -m json.tool
python scripts/analyze_weight_changes.py --base-url http://127.0.0.1:8000
```

镜像内已 COPY `scripts/`，因此也可在容器内离线跑示例驱动：

```bash
docker compose exec api python scripts/analyze_weight_changes.py
```

## API

### `POST /v1/speculative-decode`

请求体：

| 字段 | 类型 | 约束 | 含义 |
|---|---|---|---|
| `prompt_token_ids` | `int[]` | 0≤id≤64，≤1024 个 | 提示词 token ID |
| `max_new_tokens` | `int` | 0..512 | 生成长度上限 |
| `max_positions_per_round` | `int` | 1..64 | 每轮最多核验的位置数（γ） |

响应：`token_ids`（生成的 token，含结尾的 EOS）、`num_tokens`、`stop_reason`
（`eos` / `max_new_tokens`）、`num_target_model_calls`、
`total_verified_positions`、`num_draft_model_calls`、`rounds`（逐轮轨迹：
起草 token、接受数、实际追加 token、本轮核验位置数）。

### `POST /v1/greedy-decode`

请求体：`prompt_token_ids`、`max_new_tokens`。仅用目标模型逐 token 贪心解码，
返回 `token_ids` 与 `num_target_model_calls`，作为对照基准。

### `GET /v1/models` / `GET /health`

返回两套模型的形状、参数个数、权重文件与 SHA-256（证明权重固定）/ 存活探针。

### `POST /v1/weight-change-analysis`（改权重前的记录沿用判定）

改权重表之前，把**一批原投机解码请求及完整响应**（含逐轮轨迹 `rounds`）连同
**几套拟改的草稿/目标表项**一起提交；服务用**线上原权重**对留存轮次做只读的
反事实回放，逐套 × 逐条给出沿用级别、最早受影响轮次与可直接补全的反事实轨迹。
全程**不重跑解码**、**不修改线上权重**（拟改表项只作用于内存副本/覆盖），
线上继续使用原权重。短别名 `/v1/weight-impact-analysis`、
`/v1/analyze-weight-changes` 等价（后两者不在 OpenAPI 中列出）。

请求体：

| 字段 | 类型 | 含义 |
|---|---|---|
| `records[]` | 数组（1..128） | 留存试跑记录。每条含 `record_id?` 与原请求字段 `prompt_token_ids` / `max_new_tokens` / `max_positions_per_round`（可平铺，也可嵌套在 `request` 里）以及完整 `response`（即 `/v1/speculative-decode` 的响应体，响应字段也允许平铺） |
| `change_sets[]` | 数组（1..32） | 几套互相对立的拟改方案（彼此独立，均相对原权重评估，不叠加） |
| `change_sets[].change_set_id` | string | 方案 id（也接受 `id`/`name`） |
| `change_sets[].table` | `"draft"` / `"target"` | 改的是草稿 bigram 还是目标 trigram（也接受 `target_table`/`model` 等别名，`draft-bigram`/`target-trigram` 亦可） |
| `change_sets[].entries[]` | 数组 | 表项：`{"context": [t]}`（draft，1 个上下文 token，0..65 含 BOS）或 `{"context": [a,b]}`（target，末两 token），`"new_token_id": 0..64`（含 EOS） |
| `change_sets[].changes` | object | 紧凑写法：`{"45": 30}`（draft）或 `{"22,45": 62}`（target，键也支持 `[22,45]`、`22:45` 等） |

判定级别（`classification`，附中文 `classification_zh`）：

| 级别 | 中文 | 触发条件 | 工程师动作 |
|---|---|---|---|
| `full_reuse` | 完整沿用 | 拟改表项在该记录的任何轮次计算中都没有足迹（或新值与现值相同）；反事实回放的响应与留存响应逐字段一致 | 记录原样归档即可 |
| `reuse_with_completion` | 沿用补全 | 改动有足迹，但**实际发出的追加序列与轮次对齐不变**：要么只动了目标核验中未被读取的预测（分歧后丢弃位置 `usage=unused_after_divergence`、长度预算不足未发的 bonus `unused_length_cap`、被 EOS 截断未发的 bonus `unused_eos_truncation`），要么只改了草稿轨迹字段（如后来被否决的候选、EOS 槽位被目标纠正还原）。响应里的 `completion` 给出拟改权重下的完整反事实轮次与指标 | 原生成结果继续有效；用 `completion.counterfactual_rounds` 补记/标注轨迹，无需重跑 |
| `rerun_required` | 需重跑 | 扰动到达某轮**实际发出的 chunk**（改变接受数/纠正/bonus/EOS 或长度边界），该轮之后的留存轮次以旧确认前缀为起点，无法逐轮对齐 | 以该轮为 `earliest_propagation_break_round_index`（最早受影响轮），对这条记录重跑解码生成新轨迹 |
| `invalid` | 记录无效 | `rounds` 缺失、各轮 `appended_token_ids` 拼不出 `token_ids`、`round_index` 不连续，或用线上原权重回放某轮得不到留存的追加序列 | 单独标记该记录无效，不参与任何方案判定 |

每条结果还返回：`would_change_response`（留存响应体的轮次字段/指标是否会变；
纯未用预测场景为 `false`）、`earliest_affected_round_index`（任一足迹出现的最早
轮次，0-based，与 `rounds[].round_index` 同口径；另有 1-based 的
`earliest_affected_round_number`）、`earliest_response_change_round_index`、
`round_impacts[]`（逐轮 `field_changes` 旧→新与 `prediction_changes`，
每个预测带 `usage` 分类与说明）、`entry_effects[]`（每个拟改表项的现值与是否
出现在留存轨迹上）、`rerun_reason`。顶层 `matrix` 为
`{change_set_id: {record_id: classification}}` 速览矩阵，`summary.counts`
汇总四级数量，`weights` 回显线上原权重 SHA-256 并声明未改动。

关键语义在实现与测试中均有强制：

- **草稿改动即使被否决也影响轨迹**：草稿表项一旦位于某轮起草游走的上下文上，
  该轮 `drafted_token_ids`（乃至自回归后续候选、候选长度、核验数）就会变；
  分析器用拟改草稿从留存前缀重放该轮起草，再用原目标核验，而不是只看最终 token。
- **目标未用预测不推翻原响应**：`batch_next` 一次算出 `k+1` 个预测，但接受规则
  只读 `preds[0..num_accepted]`；`num_accepted` 之后的预测、以及因长度上限/
  EOS 未发出的 `preds[num_accepted]` 都属未用预测，改动它们只产生
  `reuse_with_completion`。同一个表项在不同记录里可能是“已用”也可能是“未用”
  （见下例 `T[27,62]`），按记录上下文逐套判定。
- **无效记录单独标记**：结构/拼接/回放失败的记录在每个方案下都返回 `invalid`
  及具体原因，不影响同批其他记录的判定。

#### 可调用示例（随仓库提供，已实测）

`examples/weight_change_analysis.json` 是一批 3 条记录 × 8 套方案的完整请求
（两条即 README 的 EOS / 长度上限实测记录，第三条是故意缺轮的无效记录；
8 套方案分别命中上述全部分支）。启动服务后：

```bash
# 方式一：curl 脚本（等价于下面的手写 curl）
./examples/call_weight_analysis.sh | python3 -m json.tool

# 方式二：通用 curl
curl -s -X POST http://127.0.0.1:8000/v1/weight-change-analysis \
  -H 'Content-Type: application/json' \
  --data-binary @examples/weight_change_analysis.json | python3 -m json.tool

# 方式三：示例驱动脚本（HTTP 模式，打印中文矩阵与关键证据，可存完整响应）
python scripts/analyze_weight_changes.py --base-url http://127.0.0.1:8000 \
  --output /tmp/analysis_response.json

# 不启服务也可离线跑同一批载荷（进程内用提交的原权重回放，不做解码重跑）
python scripts/analyze_weight_changes.py
```

手写最小请求（只判一条 EOS 记录、一套目标表改动）：

```bash
curl -s -X POST http://127.0.0.1:8000/v1/weight-change-analysis \
  -H 'Content-Type: application/json' \
  -d '{
    "records": [{
      "record_id": "demo-eos",
      "request": {"prompt_token_ids":[0], "max_new_tokens":32, "max_positions_per_round":4},
      "response": {
        "token_ids":[55,1,9,48,38,37,19,15,35,16,7,49,27,62,64],
        "num_tokens":15, "stop_reason":"eos",
        "num_target_model_calls":4, "total_verified_positions":15,
        "num_draft_model_calls":15,
        "rounds":[
          {"round_index":0,"drafted_token_ids":[55,22,45,47],"num_accepted":1,"appended_token_ids":[55,1],"verified_positions":4},
          {"round_index":1,"drafted_token_ids":[9,48,38,37],"num_accepted":4,"appended_token_ids":[9,48,38,37,19],"verified_positions":4},
          {"round_index":2,"drafted_token_ids":[15,35,16,7],"num_accepted":4,"appended_token_ids":[15,35,16,7,49],"verified_positions":4},
          {"round_index":3,"drafted_token_ids":[27,62,64],"num_accepted":3,"appended_token_ids":[27,62,64],"verified_positions":3}
        ]
      }
    }],
    "change_sets": [{
      "change_set_id":"target-T22-45", "table":"target",
      "changes": {"22,45": 62}
    }]
  }' | python3 -m json.tool
```

该最小请求的判定：`rec=demo-eos` → `reuse_with_completion`（沿用补全），
最早受影响轮次 `round_index=0`；`round_impacts[0].prediction_changes[0]` 为
`position=3, context=[22,45], 63→62, usage=unused_after_divergence`
（`T[22,45]` 只喂养分歧后丢弃位置的预测），原 15 个 token 的响应可直接沿用。

随仓库示例批次的实测矩阵（`examples/weight_change_analysis.json`，
`python scripts/analyze_weight_changes.py` 与对运行中服务的 curl 结果一致）：

| 方案 | rec-eos-walk（EOS 记录） | rec-cap-walk（上限记录） | rec-incomplete…（缺轮） |
|---|---|---|---|
| cs-01 `T[22,45] 63→62` 分歧后未用预测 | 沿用补全 @r0 | 完整沿用 | 无效 |
| cs-02 `T[27,62] 64→1` 同一单元两种角色 | **需重跑 @r3**（r3 用于接受 EOS） | 沿用补全 @r2（cap 未发 bonus） | 无效 |
| cs-03 `T[62,64] 64→5` EOS 截断的 bonus | 沿用补全 @r3 | 完整沿用 | 无效 |
| cs-04 `T[0,55] 1→9` r0 纠正 token | **需重跑 @r0** | 完整沿用 | 无效 |
| cs-05 `draft[45] 47→30` 被否决尾候选 | 沿用补全 @r0（轨迹字段变、追加不变） | 完整沿用 | 无效 |
| cs-06 `draft[62] 64→5` 改 EOS 槽 | 沿用补全 @r3（补全后 4 轮/核验 16 位） | 完整沿用 | 无效 |
| cs-07 `draft[0] 55→9` 首个接受候选 | **需重跑 @r0**（轮次切分错位） | 完整沿用 | 无效 |
| cs-08 `draft[60] 23→3` 无足迹 | 完整沿用 | 完整沿用 | 无效 |

汇总：完整沿用 8、沿用补全 5、需重跑 3、记录无效 8（1 条无效记录 × 8 套）。

### 请求示例

```bash
# 投机解码：提示词 [0]，γ=4，上限 32
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32,"max_positions_per_round":4}'

# 贪心对照
curl -s -X POST http://127.0.0.1:8000/v1/greedy-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0],"max_new_tokens":32}'

# 长度上限示例
curl -s -X POST http://127.0.0.1:8000/v1/speculative-decode \
  -H 'Content-Type: application/json' \
  -d '{"prompt_token_ids":[0,1],"max_new_tokens":12,"max_positions_per_round":4}'
```

## 验证

### 自动化测试（65 项，全部通过）

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
# 65 passed
```

原有 38 项要点（`tests/test_decoding.py`、`tests/test_api.py`）保持不变；
新增 `tests/test_impact.py`（27 项）覆盖权重改动分析的关键分支：

- 四级判定：无足迹 → `full_reuse`；分歧后丢弃预测 / cap 未发 bonus /
  EOS 截断 bonus → `reuse_with_completion` 且 `usage` 分类正确；
  纠正 token、已接受核验预测、草稿首候选等进入发出路径 → `rerun_required`
  且 `earliest_affected_round_index` / `earliest_propagation_break_round_index`
  指向正确轮次（含同一 `T[27,62]` 单元在 EOS 记录判重跑、在 cap 记录判补全的
  角色对照）。
- 草稿语义：被否决尾候选改动仍使 `drafted_token_ids` 变化（`would_change_response`
  按轨迹字段为 true）；改 EOS 槽后草稿多走一步、目标纠正还原 EOS，
  `completion` 的反事实轮次与指标（核验 15→16）正确；改首个接受候选导致对齐
  断裂判重跑。
- 无效记录：`rounds=[]`、拼接不一致、回放不一致三种坏记录在每个方案下均为
  `invalid` 且带原因，同批好记录照常判定；API 返回 200 而非整批失败。
- API 契约：嵌套 `request`、平铺字段、紧凑 `changes` 映射、
  `proposals/id/model/new_token` 等别名、短路由别名均可用；空批次、非法
  `table`、context 元数/越界、`new_token_id=65` 等返回 422；
  OpenAPI 列出主端点。
- 权重安全：大批量拟改前后 `app.state` 两套表 SHA-256 不变，响应回显原哈希。
- 示例产物：`examples/weight_change_analysis.json` 经 TestClient 实测返回
  200 且四级分类都出现。
- **反事实预言机**：固定种子的随机记录 × 随机单/多表项补丁，把补丁应用到
  内存表副本后**真的跑一次** `speculative_decode`（仅测试用），断言引擎的
  `full_reuse` 与真实响应逐轮一致、`reuse_with_completion` 的
  `completion.counterfactual_rounds` 与真实补丁解码逐轮一致、
  `rerun_required` 的断裂轮恰为首个追加 chunk 分歧轮、更早轮次追加序列保持
  对齐。开发期另用 983 个“逐条上下文/位置”枚举用例做过同样的交叉验证。

要点（原有）：

- `test_batch_next_matches_sequential_next`：批量核验的每个位置 ==
  目标模型顺序单步预测（批量调用不多看任何未来 token）。
- `test_verification_is_causal`：改动第 `j` 个候选，≤ `j` 位置的预测不变。
- `test_speculative_matches_greedy`：240 组随机提示词 × γ∈{1,2,4,8} ×
  上限∈{1,5,16,33,64}，投机输出与逐 token 贪心完全一致（含停止原因）。
- `test_full_match_round_occurs` / `test_mid_round_divergence_occurs`：
  整轮吻合（4/4 接受 + bonus）与中途分歧（保留前缀、接目标预测、丢弃后续）
  两种情形都真实出现。
- `test_stops_at_eos` / `test_stops_at_length_cap` /
  `test_zero_max_new_tokens`：两种停止条件与边界。
- `test_metrics_are_consistent`：调用数 = 轮数、核验位置数逐轮求和一致、
  投机调用数 ≤ 贪心调用数。
- `test_weights_are_deterministic`：同种子重建权重完全一致。

### 实测（本地 uvicorn 实跑）

**EOS 结束**（`prompt=[0], γ=4, max_new=32`）——同一轮轨迹里同时可见
中途分歧（round 0）与整轮吻合（round 1、2）：

```
投机: tokens=[55,1,9,48,38,37,19,15,35,16,7,49,27,62,64]
      stop=eos  目标模型调用=4  核验位置=15
      round0 起草[55,22,45,47] 接受1 → 追加[55,1]      # 中途分歧：接目标预测，丢弃 22,45,47
      round1 起草[9,48,38,37]  接受4 → 追加[...,19]    # 整轮吻合 + bonus
      round2 起草[15,35,16,7]  接受4 → 追加[...,49]    # 整轮吻合 + bonus
      round3 起草[27,62,64]    接受3 → 追加[27,62,64]  # 草稿提前出 EOS，全接受后停止
贪心: tokens 完全相同，目标模型调用=15
→ 少调 11 次模型（15→4），多算 15+4-15=4 个位置
```

**长度上限**（`prompt=[0,1], γ=4, max_new=12`）：

```
投机: tokens=[9,48,38,37,19,15,35,16,7,49,27,62]
      stop=max_new_tokens  目标模型调用=3  核验位置=10
      round2 起草[27,62]（受剩余预算约束只核验 2 位），接受 2，无预算追加 bonus
贪心: tokens 完全相同，目标模型调用=12
→ 少调 9 次模型（12→3），多算 10+3-12=1 个位置
```

权重哈希（`GET /v1/models` 实测）：

```
draft_bigram.npy    d97829d1ea9bd762429cdb3f8711fe678274ad4ef1b25d99f38160d2c7ff5a1c
target_trigram.npy  79dbd69e59ca03296a5e45ea02d813954f95eaa9961a28f282ec79144c14a301
```

### 本次新增分析 API 的实测（本地 uvicorn 实跑 + curl）

在交付沙箱以 `pip install -r requirements.txt -r requirements-dev.txt`
（锁定版本，Python 3.11）安装后，用与 Dockerfile 相同的命令
`uvicorn app.main:app --host 127.0.0.1 --port 8000` 启动并实测：

- `GET /health` 200；`GET /v1/models` 权重哈希仍为
  `draft d97829d1…` / `target 79dbd69e…`（原权重未被分析改动）；
- 原 `/v1/speculative-decode` 对 `prompt=[0],γ=4,cap=32` 仍返回上文
  15 token / 4 轮的同一轨迹（重构 `decide_round` 后 38 项原测试全过）；
- `./examples/call_weight_analysis.sh` 与
  `python scripts/analyze_weight_changes.py --base-url …` 均返回
  `完整沿用=8 / 沿用补全=5 / 需重跑=3 / 记录无效=8` 的矩阵，HTTP 响应与
  离线进程内回放结果完全一致；
- 别名路由 `/v1/analyze-weight-changes` 与 `proposals`/`patches`/
  `new_token` 等别名载荷实测 200；非法载荷返回 422；服务日志无 traceback；
- `python -m pytest tests/ -q` → **65 passed**。

### 环境说明

- 本仓库交付前在本机以 Python 3.11 + 上述锁定依赖实测通过（uvicorn 实跑 + curl + pytest）。
- 本次交付沙箱**没有 Docker 可执行文件/守护进程**（无 `/var/run/docker.sock`、
  无 CAP_SYS_ADMIN、unshare 用户命名空间被拒），因此
  `docker compose up --build` 仍未能在该沙箱内实际执行；已做的核对包括：
  `docker-compose.yml` YAML 解析与路径/端口/健康检查/环境变量静态核对、
  Dockerfile 指令与运行用户/COPY 路径核对、锁定依赖在本机按相同版本安装成功、
  镜像内启动命令（uvicorn）与权重路径语义（`WEIGHTS_DIR=/srv/weights`，
  脚本离线模式取 `/srv/weights`）逐项对齐，且应用代码/权重与本地实测完全一致。
  在有 Docker 的环境执行 `docker compose up --build` 后，按上一节命令即可复跑。

## 待完成

- [ ] 在有 Docker 的环境实际执行 `docker compose up --build` 并复跑
      `./examples/call_weight_analysis.sh` 与 `pytest tests/`（本沙箱无容器运行时）。
- [ ] 分析 API 目前只支持贪心确定性接受规则下的记录回放；采样解码
      （投机采样 Leviathan et al.）的记录需携带随机种子/采样值才能做同类影响判定。
- [ ] 影响判定为**记录驱动的局部反事实**：`rerun_required` 只报告最早断裂轮与
      局部差异，不代跑新轨迹；如需在 API 内直接产出补丁后的完整新响应，可再加
      一个显式 `replay` 模式（当前按需求“无须重跑解码”刻意不做）。
- [ ] 目标模型为查表式 trigram；接入真实 Transformer 时，`batch_next` 需换成
      带因果掩码的一次前向，影响分析的上下文单元也需从 `(a,b)` 表项扩展为
      权重张量/层参数级补丁。
- [ ] 单请求串行解码；未做跨请求批处理、KV 缓存、并发限流与鉴权；分析批次
      上限（128 记录 × 32 方案）为试跑量级，未做压测。
- [ ] 指标仅为单次响应内统计；未暴露 Prometheus 等聚合指标端点。
- [ ] 词表 65、γ≤64、上限 512 均为试跑量级，未做压测与调优。
