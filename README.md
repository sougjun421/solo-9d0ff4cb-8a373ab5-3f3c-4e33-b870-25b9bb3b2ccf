# 封口质检双工位并行训练服务（FastAPI + Docker Compose）

训练一个**封口质量二分类逻辑回归模型**：接收两份**有序的本地 PNG 清单**（每张图标为
`完好 intact` 或 `破损 broken`），两个 CPU 工位各读一份清单，以 PNG 的**灰度均值与方差**
为特征，**并行训练同一个模型**。读不出来的图会把**文件名与原因**返回，同批其余照片继续训练；
任一步任一工位中断时，权重与两边取样位置都停在步前，可原样重试该步。

在训练服务之上新增**送检分拣 API**：指定训练会话、**已提交步号**与一张本地 PNG，
服务端用该步提交后的权重生成定点参数、把既有图像特征按配套尺度量化为整数，
由**本地模拟的有符号 32 位分拣控制器**实际执行乘加（每次运算逐条核对 i32 范围）；
只有计入系数与特征量化误差后仍能**保证与原模型同判**才采用整数结果直接分拣，
临界照片转人工或由服务端复算（仅复算时计算原模型分数），并返回工件去向与所用路径。
一键试跑见 `POST /demo/inspection-triage` 与本文第 3.4 / 4.1 节。

---

## 1. 需求 → 实现对照

| 需求 | 实现 |
| --- | --- |
| FastAPI 接收两份有序本地 PNG 清单，每张图标完好/破损 | `POST /sessions`，body 为 `manifests: [清单A, 清单B]`，条目 `{path, label}`，标签支持 `intact/broken`、`完好/破损`、`0/1` 等写法（`app/schemas.py`、`app/labels.py`） |
| 两个 CPU 工位各读一份 | 一个会话绑定两个工位；每步用 `ThreadPoolExecutor(max_workers=2)` 让两个工位**并行**读取各自清单（`app/engine.py::_run_station`） |
| 用灰度均值和方差训练同一个逻辑回归模型 | `app/imaging.py`（Pillow 转灰度 + numpy 算均值/总体方差）；`app/model.py`（2 特征 + 偏置的逻辑回归，共享一份权重 `[w_mean, w_var, bias]`） |
| 每步两边从同一份权重出发 | 步开始时拍 `W0 = session.weights.copy()`，两个工位都只在 `W0` 上算梯度 |
| 按相同上限各取一批 | 会话级 `batch_cap`（默认 4），每工位每步取 `min(cap, 剩余条目)` 条，坏图也占一个取样位置 |
| 梯度按有效样本总数平均 | 两工位各自返回梯度**求和** `g_sum_i` 与有效数 `n_i`；协调器 `g = (g_sum_A + g_sum_B) / (n_A + n_B)`，再 `W ← W - lr·g` |
| 两批都没有有效样本就只推进取样位置 | `total_valid == 0` 时权重不变、梯度为 null，两边游标仍推进到本窗口末尾，步报告 `skipped_update=true` |
| 读不出的图返回文件名，其余继续 | 单图读取异常被工位捕获，写入 `unreadable[{station,path,filename,reason,...}]`，同窗口继续；会话级累计 + 每步明细 |
| 任一工位中断，权重和两边位置停在步前，可重试原步 | 步的所有状态变更只在两工位都成功后于唯一提交点发生；`StationInterrupted` 抛出时不提交，返回 `409` + 步前状态；一次性故障自动解除，再次 `POST /sessions/{id}/steps` 重试同一 `attempt`、同一窗口 |
| Docker Compose 启动，从 /docs 试跑内置坏图和中断样例 | `Dockerfile` + `docker-compose.yml`；`POST /demo/bad-images`、`POST /demo/interrupt-retry` 一键编排；`http://localhost:8000/docs` |
| 分拣控制器只能用有符号 32 位整数打分 | 新增 `app/fixedpoint.py`：定点量化 + `SimulatedInt32Controller` 对每次乘法/加法逐条做 `[-2³¹, 2³¹-1]` 检查并留逐运算轨迹，越界抛 `Int32OverflowError` |
| 送检 API：指定训练会话、**已提交步号**、本地 PNG | `POST /sessions/{id}/inspections`（兼容 `POST /inspections` 与 `/inspect` 别名），body `{step, path, fallback?, feature_scale?, weight_scale?}`（`app/inspection.py`、`app/schemas.py`） |
| 用该步提交后的权重生成定点参数，特征按配套尺度转整数 | 取 `history[step-1].weights_after` 快照；`zq=round(z·Sf)`、`wq=round(w·Sw)`、`bq=round(bias·Sf·Sw)`；默认在 i32 安全候选中按 `Q=Sf·Sw` 降序自动选最高精度尺度，也可显式指定 |
| 计入系数与特征量化误差，能保证与原模型同判才采用整数结果 | 最坏舍入界 `Dmax=(|w_mean·Sw|+|z_mean·Sf|+|w_var·Sw|+|z_var·Sf|)/2+1`（整数单位）；仅当 `|score| > Dmax+guard` 才判 `integer_direct`，默认路径**不计算原模型分数** |
| 其余照片转人工或服务端复算；只有复算才算原模型分；训练推进仍用送检选中权重 | `fallback="manual"`（默认）→ `manual_review` 并回传原因；`fallback="recompute"` → 仅此分支调用 `compute_original_model_score`；权重固定取该步 `weights_after`，demo 用训练到第 4 步后重放第 1 步核对参数/分数一致 |
| 返回工件去向与所用路径；转检/读图失败说明原因 | 响应顶层 `disposition/destination/route_path/artifact` 与 `reason_code/reason`；`image_unreadable`、`int32_overflow`、`quantization_margin_insufficient` 均为 200 结构化结果 |
| 从 /docs 试送能直接判定和需要转检的照片 | `POST /demo/inspection-triage` 一键 10 个 case（5 直接 / 4 转人工 / 1 复算），含确定性合成的临界 PNG 与强制越界尺度；`scripts/curl_inspection.sh` 命令行演练 |
| 交付前自测临界分数与乘加越界 | `scripts/self_test.py` 扩到 **92 项**：i32 边界常量、`46340²/46341²`、加减溢出轨迹、2000 组随机定点性质测试（保证组判级全同号）、80 组真实样本×步选尺度、HTTP 全路径 |
| 查看权重与各步有效样本数 | 每个步报告含 `weights_before/after`、`gradient_averaged_by_total_valid`、`total_valid`、`station_valid_counts`；`GET /sessions/{id}` 含完整历史 |

## 2. 快速开始（Docker Compose，推荐）

```bash
docker compose up --build
```

容器启动时入口脚本会幂等生成内置 PNG 样例到 `/data/samples/`（compose 把宿主机
`./data` 挂载到 `/data`，生成的图片在宿主机 `./data/samples` 下也能直接查看）。

然后打开：

- **Swagger UI（试跑主入口）**：http://localhost:8000/docs
- ReDoc：http://localhost:8000/redoc
- 健康检查：http://localhost:8000/health

停止：`docker compose down`（样例与镜像保留；加 `-v` 删命名卷，本项目用的是 bind 挂载）。

> 若 8000 端口被占用，可改 `docker-compose.yml` 端口映射，或本机直接运行（见第 5 节）。

## 3. 在 /docs 里试跑内置样例

### 3.1 坏图处理（一键）

在 `/docs` 找到标签 **「内置样例」** → `POST /demo/bad-images` → **Try it out** → **Execute**。

该场景两个工位各 16 条有序 PNG、`batch_cap=4`，共 4 步，其中：

- 每工位植入 6 张读不出的图：伪 PNG 字节（`*_unread_notpng_*.png`）、空文件（`*_unread_empty_*.png`）、
  截断 PNG（`*_unread_trunc_*.png`），共 **12 张坏图**；
- 第 2 步两工位各遇到 2 张坏图（有效数 2+2）；
- **第 3 步两边窗口 4 条全是坏图 → 有效样本 0，仅推进位置**（响应中 `skipped_update: true`）；
- 第 4 步正常训练。

响应里重点看：

- `per_step_valid_counts`：每步 `[总有效数, [工位A有效, 工位B有效], 坏图数, 是否跳过更新]`
  实际为 `[(1,8,[4,4],0), (2,4,[2,2],4), (3,0,[0,0],8,skipped), (4,8,[4,4],0)]`；
- `unreadable` / `unreadable_filenames`：12 个读不出的文件名与原因
  （`UnidentifiedImageError: cannot identify image file ...`、`OSError: image file is truncated` 等）；
- `steps[].weights_before / weights_after` 与 `gradient_averaged_by_total_valid`；
- `final_weights` 与 `evaluation`（20 张可读样本回代准确率，内置种子下为 1.0）。

### 3.2 工位中断 → 回滚 → 重试（一键）

`POST /demo/interrupt-retry` → Execute。

该场景两工位各 12 张可读 PNG、共 3 步；服务端在**第 2 次步尝试对工位 B 注入一次性中断**，
时间线 `timeline` 完整记录：

1. `step_1_committed`：第 1 步提交，权重 W1、游标 `[4,4]`；
2. `step_2_first_attempt_interrupted`：抛出 `station_interrupted`，
   `core_state_after_failure` 与步前完全一致（`verification` 中
   `weights_unchanged_after_interrupt / cursors_unchanged_after_interrupt /
   step_count_unchanged_after_interrupt` 均为 `true`）；
3. `step_2_retry_committed`：重试同一原步，`retry_core_before` 证明重试从
   **同一权重 W1、同一窗口起点 `[4,4]`** 出发；
4. 继续第 3 步并 `completed`；`retry_used_same_pre_step_weights_and_windows=true`。

### 3.3 手工演练中断与重试（任意会话）

1. `POST /sessions`：用 `/docs` 中预置的「创建时预置第2步工位B中断」示例，或自己构造两份清单
   （路径用容器内 `/data/samples/...`）。
2. `POST /sessions/{id}/steps`：第 1 步正常 200。
3. `POST /sessions/{id}/faults`，body `{"station": 1, "at_attempt": 2}` 武装中断
   （也可用便捷接口 `POST /sessions/{id}/interrupt` 武装**下一步**）。
4. 再次 `POST /sessions/{id}/steps`：返回 **409**，`detail.error="station_interrupted"`，
   `detail.session_state` 显示 `step`、`weights`、两边 `cursors` 全部停在步前；
   一次性故障已消耗。
5. 再调一次 `POST /sessions/{id}/steps`：**200**，即重试原步成功；
   `GET /sessions/{id}` 可随时查看权重、游标与 `history`。

命令行等价演练：

```bash
DATA_PREFIX=/data bash scripts/curl_walkthrough.sh
# 本机直接跑 uvicorn 时：
DATA_PREFIX=$PWD/data BASE_URL=http://127.0.0.1:8000 bash scripts/curl_walkthrough.sh
```

### 3.4 定点整数送检分拣（新增）

在 `/docs` 找到标签 **「内置样例」** → `POST /demo/inspection-triage` → Execute。
该场景自动创建一个 `bad_images` 训练会话、提交第 1 步拿到 W1，并用 W1 在决策边界附近
**确定性合成一张临界 PNG**（`./data/samples/inspection_triage/tri_critical_boundary_step1.png`，
容器内 `/data/samples/inspection_triage/...`），随后共试送 10 张次：

| case | 照片 / 参数 | 结果（本环境实测，固定种子可复现） |
| --- | --- | --- |
| 01 | `a_intact_01.png`，step=1，自动尺度 | `integer_direct` → 完好，`score=-3770206`（Q=4194304，重建 logit≈-0.899），保证成立 |
| 02 | `a_broken_01.png`，step=1 | `integer_direct` → 破损，`score=976904`（≈+0.233，早期步小余量仍在量化保证内） |
| 03 | 临界合成图，step=1，`fallback=manual` | `manual_review` / `quantization_margin_insufficient`：`score=-16`，而误差界 `Dmax+guard≈2016`，不能保证同判；**未计算原模型分数** |
| 04 | 同临界图，`fallback=recompute` | `server_recompute`：原模型 `logit=-0.000326`、`P(破损)=0.499919` → 完好（仅本分支算分） |
| 05 | `a_unread_notpng_01.png` | `manual_review` / `image_unreadable`：`UnidentifiedImageError: cannot identify image file ...` |
| 06 | `a_unread_empty_01.png` | `manual_review` / `image_unreadable`：空文件解码失败原因 |
| 07 | `a_intact_01.png`，显式 `Sf=200000, Sw=20000` | `manual_review` / `int32_overflow`：第一条乘法 `-8393 × 314578 = -2640253154` 超出 i32，轨迹保留失败运算 |
| 08 | 训练推进到第 4 步后重放 case 01（仍 step=1） | `integer_direct`，定点参数与 `score=-3770206` 与 case 01 **完全一致**（权重固定在第 1 步提交快照） |
| 09 | `a_intact_01.png`，step=4（最终权重） | `integer_direct` → 完好，`score=-1876274`（≈-0.447） |
| 10 | `a_broken_01.png`，step=4 | `integer_direct` → 破损，`score=15233936`（≈+3.632） |

报告里的 `verification` 块 9 项核对全部为 `true`，`float_crosscheck_for_direct_cases`
用演示编排层独立复算确认 4 个直接采用结论与浮点模型符号一致（注意：这是 demo/自测层的
交叉核对；**送检 API 的默认 `manual` 路径本身不计算原模型分数**）。

命令行等价演练（会逐张调用真实 HTTP 接口并打印去向/轨迹/保证）：

```bash
DATA_PREFIX=/data bash scripts/curl_inspection.sh
# 本机 uvicorn：
DATA_PREFIX=$PWD/data BASE_URL=http://127.0.0.1:8000 TMP_DIR=/tmp bash scripts/curl_inspection.sh
```

也可以在 `/docs` 的 **「送检·定点控制器」** 标签下直接对任意已有会话试送，
请求体示例（容器内路径）：

```json
{
  "step": 4,
  "path": "/data/samples/bad_images/station_a/a_intact_01.png",
  "fallback": "manual"
}
```

## 4. API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务信息与链接 |
| GET | `/health` | 健康检查（compose healthcheck 用） |
| GET | `/meta` | 特征变换、标签、梯度规则约定 |
| GET | `/demo/scenarios` | 内置场景目录 |
| POST | `/demo/bad-images` | 一键跑坏图场景，返回完整报告 |
| POST | `/demo/interrupt-retry` | 一键跑中断回滚重试场景 |
| POST | `/sessions` | 创建会话，提交两份清单 + `batch_cap` + `learning_rate` + 可选 `fault` |
| GET | `/sessions` | 会话摘要列表 |
| GET | `/sessions/{id}` | 会话完整状态（权重/游标/累计坏图/全部步记录） |
| POST | `/sessions/{id}/steps` | 执行一个同步步（中断返回 409） |
| POST | `/sessions/{id}/run` | 连续执行到完成或 `max_steps` |
| POST | `/sessions/{id}/faults` | 武装指定工位/尝试的故障 |
| DELETE | `/sessions/{id}/faults` | 清除故障 |
| POST | `/sessions/{id}/interrupt` | 便捷武装下一步中断 |
| POST | `/sessions/{id}/inspections` | **送检一张本地 PNG**：用第 `step` 步提交后权重做定点 i32 打分，返回去向/路径/误差保证/控制器轨迹 |
| POST | `/sessions/{id}/inspect` | 送检别名（同 `/inspections`） |
| POST | `/inspections` | 顶层送检（body 带 `session_id`），兼容脚本/外部系统 |
| POST | `/inspect` | 顶层送检别名 |
| POST | `/demo/inspection-triage` | 一键跑定点送检全路径（直接判定/临界转人工/复算/读图失败/i32 越界/权重固定核对） |

### 4.1 送检请求与响应约定

请求体（`POST /sessions/{id}/inspections`）：

```json
{
  "step": 4,
  "path": "/data/samples/bad_images/station_a/a_intact_01.png",
  "fallback": "manual",
  "feature_scale": null,
  "weight_scale": null
}
```

- `step`：**已成功提交的步号**（1..会话当前步数）；服务端取
  `session.history[step-1].weights_after`（该步提交后的权重快照）。
  `step > session.step` → `400 step_not_committed`；会话不存在 → `404`；
  `step<1`、尺度只给一个等 → `422`。
- `path`：服务进程/容器内可访问的本地 PNG（与训练清单同一约定，不做文件上传）。
- `fallback`：整数结果不满足保证或 i32 越界时的去向。
  `manual`（默认）→ `manual_review`（人工队列，**不算原模型分**）；
  `recompute`（或 `"recompute": true`）→ `server_recompute`，此时才计算
  原浮点模型 `logit/P(破损)/判级`。
- `feature_scale/weight_scale`：可选，显式指定 `Sf/Sw`（1..10^7，必须成对）；
  省略时自动搜索 i32 安全且 `Q=Sf·Sw` 最大的候选组合。

响应关键字段（所有业务去向均为 HTTP 200，错误原因在 `reason_code/reason`）：

| 字段 | 含义 |
| --- | --- |
| `disposition` | `integer_direct` / `manual_review` / `server_recompute` |
| `destination` / `destination_zh` | `sorting_controller_auto`（控制器自动判定）/ `manual_review_queue`（人工复检队列）/ `server_float_recompute`（服务端复算） |
| `route_path` | 实际所用路径：`integer_fixed_point_controller` / `manual_queue` / `server_float_model_recompute` |
| `artifact` | `{photo_path, filename, destination, route_path, adopted_verdict}`，即工件去向与所用图片路径 |
| `weights_source` | 所用会话/步号/`weights_after_commit` 权重，证明固定取自该步 |
| `fixed_point` | `Sf/Sw/Q`、量化特征与量化系数 `wq_mean/wq_var/bias_q`、尺度搜索信息与映射公式 |
| `controller` | 模拟控制器真实打分：`score`、判级、`all_multiply_add_results_within_int32` 与逐运算 `ops`（含每个乘积/和的结果与 i32 检查） |
| `guarantee` | `Dmax`、`guard`、`|score|`、判据与 `guaranteed_same_verdict_as_float_model`；`original_float_score_computed=false` |
| `reason_code` / `reason` | `quantization_margin_insufficient`（临界）、`int32_overflow`（乘加越界，附越界运算）、`image_unreadable`（读图失败，附异常类型与原因）、`fallback_server_recompute` |
| `server_recompute` | 仅 `fallback=recompute` 分支出现：原模型 `logit/probability_broken/verdict` |

每次送检的摘要与完整结果都会追加到 `GET /sessions/{id}` 的 `inspections` 列表。

### 清单格式

```json
{
  "batch_cap": 4,
  "learning_rate": 1.0,
  "manifests": [
    {
      "name": "station_a",
      "entries": [
        {"path": "/data/my_photos/a_001.png", "label": "intact"},
        {"path": "/data/my_photos/a_002.png", "label": "破损"}
      ]
    },
    {
      "name": "station_b",
      "entries": [
        {"path": "/data/my_photos/b_001.png", "label": "完好"},
        {"path": "/data/my_photos/b_002.png", "label": "破损"}
      ]
    }
  ]
}
```

- `path` 是**运行服务的进程/容器内可访问的本地路径**（本项目不做上传；如需在容器内使用自己的图，
  把宿主机目录挂到 `/data`，例如在 compose 增加 `./my-images:/data/my-images`）。
- 清单顺序就是取样顺序；每步从各自游标位置取最多 `batch_cap` 条。
- 标签归一：`intact/ok/good/完好/正常/合格/0/false` → 0；
  `broken/defect/damaged/crack/破损/缺陷/裂纹/1/true` → 1。

## 5. 不使用 Docker 时本地运行

需要 Python 3.11+ 与依赖（`fastapi uvicorn numpy pillow httpx`）：

```bash
python3 -m pip install -r requirements.txt          # 或装进 venv / --target
python3 scripts/prepare_samples.py                  # 生成 ./data 内置样例
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## 6. 自测

```bash
python3 scripts/self_test.py
# Docker 内：
docker compose exec api python scripts/self_test.py
```

`scripts/self_test.py` 共 **92 项**检查，覆盖：

- 坏图场景：各步有效样本数 `[8,4,0,8]`、12 个坏文件名全覆盖、坏图原因非空、
  零有效步 `skipped_update` 且权重不变、全坏窗口后继续训练、最终回代准确率 ≥ 0.9；
- 中断场景：异常抛出、回滚后步数/权重/游标一致、重试使用同一权重与同一窗口、最终完成；
- 引擎级：一次性故障消耗后重试成功、`fire_once=false` 持久故障可重复中断且状态始终步前；
- 定点控制器（新增）：i32 边界 `46340²=2147395600` 合法 / `46341²=2147488281` 越界、
  `INT32_MAX+1` 与 `INT32_MIN-1` 加减溢出、控制器乘法/加法越界轨迹、
  舍入残差界（2000 随机值）、手算定点样例（`w=0.1,z=1,Sf=Sw=100 → A=1000,Q=10000`）、
  临界分数 `A=0` 保证不成立与高尺度远离阈值保证成立、
  **2000 组随机权重/特征/尺度性质测试**（凡保证采用则整数判级必与浮点模型同号且误差不超界）、
  内置 20 张可读样本 × 4 步 = 80 组自动选尺度全部 i32 安全且保证组判级一致；
- 送检 HTTP（新增，FastAPI TestClient 走完整 ASGI）：`/demo/inspection-triage` 九项核对全 True、
  会话内/顶层/别名三种送检入口、直接判定与 demo 同参数结果一致、响应含去向与路径、
  临界 manual 不算分、临界 recompute 回传原模型 logit/概率、读图失败结构化原因、
  强制大尺度抓到乘法越界、`step=99 → 400 step_not_committed`、未知会话 404、
  单尺度/`step=0` → 422、`GET /sessions/{id}` 含送检记录；
- HTTP（原有）：`/health`、`/docs` HTML、OpenAPI 路径与示例（含新端点）、
  三个 demo 端点、创建/步/409/重试/run、`/interrupt`、422/404 校验、`station_a/station_b` 别名。

自测默认使用独立临时目录生成样例，不污染仓库 `data/`
（若容器环境已注入 `SEAL_QC_DATA_DIR=/data`，则复用挂载目录中的幂等样例）。

命令行端到端演练（真实 uvicorn + curl，非 TestClient）：
`DATA_PREFIX=/data bash scripts/curl_inspection.sh`（新增，送检全路径）与
`DATA_PREFIX=/data bash scripts/curl_walkthrough.sh`（训练中断流程）。

## 7. 模型与样例说明

- 图像：Pillow 打开并强制解码（截断图在此报错），`convert("L")` 灰度化，
  numpy 计算均值与**总体方差**（`ddof=0`）。
- 特征固定变换（所有工位/所有步一致）：
  `z_mean=(mean-128)/64`，`z_var=variance/512`。
  内置合成数据中完好图方差中位数约 15、裂纹破损图约 1356，类别可分；
  逻辑回归为普通 BCE + 全批平均梯度 + 朴素梯度下降，无正则（教学/流程演示定位）。
- 内置 PNG 全部由 `app/samples.py` 用固定种子确定性生成（64×64/128×128 灰度图，
  完好=高亮低噪声+淡边框，破损=底图+深色裂纹折线/缺损），不依赖网络或外部素材。

## 8. 目录结构

```
.
├── app/
│   ├── main.py             # FastAPI 路由、OpenAPI 示例、409 中断响应、送检路由
│   ├── schemas.py          # 请求模型与标签校验（含 InspectionParams）
│   ├── labels.py           # 标签归一化
│   ├── imaging.py          # PNG 读取 + 灰度均值/方差 + 不可读异常
│   ├── model.py            # 逻辑回归、特征变换、梯度/BCE/原模型分数
│   ├── fixedpoint.py       # 定点量化 + 模拟 i32 控制器 + 乘加越界检查 + 量化误差保证
│   ├── inspection.py       # 送检编排：选步权重 → 定点参数 → 控制器打分 → 去向决策/复算
│   ├── inspection_demo.py # /demo/inspection-triage 编排 + 临界 PNG 确定性合成
│   ├── engine.py           # 会话、双工位并行步、原子提交、中断回滚、评估、送检记录
│   ├── samples.py          # 确定性内置样例生成与场景清单
│   ├── demo.py             # 两个训练 /docs 一键场景编排与核对报告、场景目录
│   └── config.py           # 环境变量配置
├── scripts/
│   ├── prepare_samples.py    # 生成内置样例（Docker 构建/入口也会调用）
│   ├── self_test.py          # 92 项端到端自测（含定点/临界/越界/送检 HTTP）
│   ├── curl_walkthrough.sh   # 训练 + 中断命令行演练
│   ├── curl_inspection.sh    # 送检全路径命令行演练（直接/转检/复算/坏图/越界/错误码）
│   └── docker-entrypoint.sh   # 容器入口：先生成样例再启动 uvicorn
├── data/samples/      # 运行期生成（.gitignore 忽略；compose bind 挂载）
│   ├── bad_images/            # 坏图训练场景
│   ├── interrupt_retry/       # 中断重试场景
│   └── inspection_triage/     # 送检 demo 合成的临界 PNG 等
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
└── README.md
```

## 9. 已验证 / 未覆盖（边界）

**已在本环境实际验证**：

- `scripts/self_test.py` **92 项全部通过**（含原有 56 项与新增 36 项定点/送检检查；
  其中 2000 组随机定点性质测试中 1746 组满足保证，保证组判级与浮点模型 100% 同号，
  误差界断言全部成立）。
- 以与容器 CMD 相同的命令（`python -m uvicorn app.main:app --host 0.0.0.0 --port 8000`，
  依赖按 `requirements.txt` 精确版本安装在本地目标目录、Python 3.11）启动真实进程，
  用 curl 实测：`/health`、`/docs`（Swagger HTML 200）、`/openapi.json`（新标签/路径/示例齐全）、
  `POST /demo/inspection-triage`（10 case、9 项 verification 全 true）、
  `scripts/curl_inspection.sh` 全流程（直接判定、临界转人工、复算 logit=-0.000326、
  两类读图失败原因、强制尺度乘法越界轨迹、step=99 → 400、未知会话 → 404、
  `/inspections` 与 `/inspect` 别名），服务日志无 500/Traceback。
- 复跑原有 `scripts/curl_walkthrough.sh` 覆盖的训练/中断链路与两个旧 demo
  （自测中的 HTTP 段已再次全量通过），新功能未改变既有训练协议与响应结构
  （仅在 `GET /sessions/{id}` 增加 `inspections` 字段）。
- `docker-compose.yml` 通过 YAML 解析与 Compose 规范人工核对；`requirements.txt`
  中全部锁定版本（fastapi 0.165.1 / pydantic 2.14.4 / numpy 2.4.6 / pillow 13.0.0 等）
  已在本机 Python 3.11 实际安装成功，Dockerfile 的 `pip install` 与 `COPY app/scripts`
  会自动包含新增的 `fixedpoint.py / inspection.py / inspection_demo.py` 与
  `curl_inspection.sh`，无需新增依赖。

**本沙箱没有 Docker daemon / docker CLI（也不允许 unprivileged user namespace）**，
因此未能在此环境实际执行 `docker compose up --build`；在有 Docker 的环境中执行
第 2 节命令即可复现，容器内可再跑 `docker compose exec api python scripts/self_test.py`。
Compose 配置与 Dockerfile 按规范编写，运行时路径已用等价的本机 uvicorn 进程验证。

**已知边界 / 还可继续做**：

- 会话与送检记录保存在进程内存，服务重启后训练会话/历史/送检记录丢失
  （样例 PNG 与合成临界图在挂载卷 `./data` 中保留）；如需持久化可加 SQLite/Redis。
- 定点尺度目前**按单次送检的照片与选中步权重自动搜索**（取 i32 安全的最高 `Q`），
  也支持请求显式指定 `Sf/Sw` 以固定控制器固件格式；若要让一个尺度 profile 跨整张产线
  所有照片复用，可增加“按会话步生成 profile + 全量特征范围校验”的管理接口。
- 误差保证是**保守最坏界**（舍入残差 ±0.5 + 浮点核算 guard），因此距阈值约
  `Dmax/Q`（本样例高尺度下约 1e-3 量级 logit）以内的照片会转人工——这是刻意的
  安全侧设计；临界合成图 `tri_critical_boundary_step1.png` 即为此类用例。
  若业务上希望减少转检率，可在控制器支持 64 位中间累加或更宽寄存器时放宽 i32 约束，
  或引入更紧的区间算术界。
- 模拟控制器是服务端内的**参考实现**（Python 精确整数 + 逐条 i32 检查），
  用于验证参数集与打分协议；真实 PLC/分拣控制器需按其实际指令集与饱和/回绕语义
  对接（本服务在任何越界时都选择转人工/复算，绝不依赖回绕结果）。
- 中断是**确定性故障注入**（武装故障/`/interrupt`），用于严格验证回滚重试协议；
  真实进程被 kill 的场景需要配合后台任务与持久化游标（当前步协议本身已保证状态原子性）。
- 模型是 2 特征线性逻辑回归的流程演示，不是真实封口检测精度方案；
  生产可替换为 CNN/视觉模型，但“清单 → 双工位同步步 → 原子提交 → 送检定点控制器”
  的编排与量化保证协议可直接复用。
- 目前每步在单个 API 进程内用 2 个线程并行工位（Pillow/numpy 的 C 层解码会释放 GIL）；
  若要多机/多容器工位，可把 `_run_station` 换成任务队列 worker，提交协议不变。
