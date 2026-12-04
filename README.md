# 封口质检双工位并行训练服务（FastAPI + Docker Compose）

训练一个**封口质量二分类逻辑回归模型**：接收两份**有序的本地 PNG 清单**（每张图标为
`完好 intact` 或 `破损 broken`），两个 CPU 工位各读一份清单，以 PNG 的**灰度均值与方差**
为特征，**并行训练同一个模型**。读不出来的图会把**文件名与原因**返回，同批其余照片继续训练；
任一步任一工位中断时，权重与两边取样位置都停在步前，可原样重试该步。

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

`scripts/self_test.py` 共 56 项检查，覆盖：

- 坏图场景：各步有效样本数 `[8,4,0,8]`、12 个坏文件名全覆盖、坏图原因非空、
  零有效步 `skipped_update` 且权重不变、全坏窗口后继续训练、最终回代准确率 ≥ 0.9；
- 中断场景：异常抛出、回滚后步数/权重/游标一致、重试使用同一权重与同一窗口、最终完成；
- 引擎级：一次性故障消耗后重试成功、`fire_once=false` 持久故障可重复中断且状态始终步前；
- HTTP（FastAPI TestClient 走完整 ASGI）：`/health`、`/docs` HTML、OpenAPI 路径与示例、
  两个 demo 端点、创建/步/409/重试/run、`/interrupt`、422/404 校验、`station_a/station_b` 别名。

自测默认使用独立临时目录生成样例，不污染仓库 `data/`。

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
│   ├── main.py        # FastAPI 路由、OpenAPI 示例、409 中断响应
│   ├── schemas.py     # 请求模型与标签校验
│   ├── labels.py      # 标签归一化
│   ├── imaging.py     # PNG 读取 + 灰度均值/方差 + 不可读异常
│   ├── model.py       # 逻辑回归、特征变换、梯度/BCE
│   ├── engine.py      # 会话、双工位并行步、原子提交、中断回滚、评估
│   ├── samples.py     # 确定性内置样例生成与场景清单
│   ├── demo.py        # 两个 /docs 一键场景编排与核对报告
│   └── config.py      # 环境变量配置
├── scripts/
│   ├── prepare_samples.py   # 生成内置样例（Docker 构建/入口也会调用）
│   ├── self_test.py         # 56 项端到端自测
│   ├── curl_walkthrough.sh  # 命令行演练
│   └── docker-entrypoint.sh # 容器入口：先生成样例再启动 uvicorn
├── data/samples/      # 运行期生成（.gitignore 忽略；compose bind 挂载）
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .dockerignore
└── README.md
```

## 9. 已验证 / 未覆盖（边界）

**已在本环境实际验证**：`scripts/self_test.py` 56 项全部通过；以真实 uvicorn 进程启动后
用 curl 实测 `/docs`、`/openapi.json`、两个 demo 端点与 `curl_walkthrough.sh` 全流程
（409 回滚体、重试 200、`/run` 完成）均符合预期。

**本沙箱没有 Docker daemon / docker CLI**，因此未能在此环境实际执行
`docker compose up --build`；compose 文件按 Compose 规范编写并做了 YAML/配置校验，
依赖版本与本地实测一致（Python 3.11）。在有 Docker 的环境中执行第 2 节命令即可复现。

**已知边界 / 还可继续做**：

- 会话保存在进程内存，服务重启后训练会话与历史丢失（样例文件在挂载卷中保留）；
  如需持久化可加 SQLite/Redis 与任务表。
- 中断是**确定性故障注入**（武装故障/`/interrupt`），用于严格验证回滚重试协议；
  真实进程被 kill 的场景需要配合后台任务与持久化游标（当前步协议本身已保证状态原子性）。
- 模型是 2 特征线性逻辑回归的流程演示，不是真实封口检测精度方案；
  生产可替换为 CNN/视觉模型，但“清单 → 双工位同步步 → 有效样本平均梯度 → 原子步”的
  编排协议可直接复用。
- 目前每步在单个 API 进程内用 2 个线程并行工位（Pillow/numpy 的 C 层解码会释放 GIL）；
  若要多机/多容器工位，可把 `_run_station` 换成任务队列 worker，提交协议不变。
