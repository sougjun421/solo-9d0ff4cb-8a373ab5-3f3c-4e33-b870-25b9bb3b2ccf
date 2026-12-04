#!/usr/bin/env bash
# 命令行演练：健康检查 -> 两个内置样例 -> 手工“武装中断 / 409 / 回滚核对 / 重试”。
#
# 用法：
#   BASE_URL=http://localhost:8000 DATA_PREFIX=/data bash scripts/curl_walkthrough.sh
#
# 在 Docker Compose 下：DATA_PREFIX 默认 /data（容器内样例根目录）。
# 本机直接跑 uvicorn 时，把 DATA_PREFIX 指到仓库的 ./data 绝对路径。
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
DATA_PREFIX="${DATA_PREFIX:-/data}"
PY="${PYTHON:-python3}"

say() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
# 从 JSON 中取字段：jget 'a.b' file
jget() { "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); cur=d
for k in sys.argv[2].split("."):
    cur=cur[int(k)] if k.isdigit() else cur[k]
print(json.dumps(cur, ensure_ascii=False, indent=2))' "$1" "$2"; }

say "1) 健康检查"
curl -fsS "$BASE_URL/health"; echo

say "2) 内置坏图样例 POST /demo/bad-images（摘要）"
curl -fsS -X POST "$BASE_URL/demo/bad-images" -o /tmp/sealqc_bad.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_bad.json"))
print("session:", d["session_id"], "status:", d["status"])
print("各步有效样本数:", [(r["step"], r["total_valid"], r["station_valid"]) for r in d["per_step_valid_counts"]])
print("零有效步:", d["summary"]["zero_valid_steps"])
print("最终权重:", {k: round(v, 4) for k, v in d["final_weights"].items()})
print("回代准确率:", d["evaluation"]["accuracy"], d["evaluation"]["confusion"])
print("读不出的图（文件名 -> 原因）:")
for u in d["unreadable"]:
    print("  -", u["filename"], "=>", u["reason"][:80])
PYEOF

say "3) 内置中断重试样例 POST /demo/interrupt-retry（校验块）"
curl -fsS -X POST "$BASE_URL/demo/interrupt-retry" -o /tmp/sealqc_ir.json
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_ir.json"))
print(json.dumps(d["verification"], ensure_ascii=False, indent=2))
print("各步有效样本数:", [(r["step"], r["total_valid"]) for r in d["per_step_valid_counts"]])
print("最终权重:", {k: round(v, 4) for k, v in d["final_weights"].items()})
PYEOF

say "4) 手工会话：创建两份清单（引用内置 interrupt_retry 样例前 8 条/工位，共 2 个窗口）"
cat > /tmp/sealqc_session.json <<JSON
{
  "name": "curl 手工演练",
  "batch_cap": 4,
  "learning_rate": 1.0,
  "manifests": [
    {"name": "station_a", "entries": [
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_intact_01.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_broken_01.png", "label": "broken"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_intact_02.png", "label": "完好"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_broken_02.png", "label": "破损"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_intact_03.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_broken_03.png", "label": "broken"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_intact_04.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_a/ir_a_broken_04.png", "label": "broken"}
    ]},
    {"name": "station_b", "entries": [
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_intact_01.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_broken_01.png", "label": "broken"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_intact_02.png", "label": "完好"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_broken_02.png", "label": "破损"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_intact_03.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_broken_03.png", "label": "broken"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_intact_04.png", "label": "intact"},
      {"path": "$DATA_PREFIX/samples/interrupt_retry/station_b/ir_b_broken_04.png", "label": "破损"}
    ]}
  ]
}
JSON
curl -fsS -X POST "$BASE_URL/sessions" -H 'Content-Type: application/json' \
  --data @/tmp/sealqc_session.json -o /tmp/sealqc_created.json
SID=$("$PY" -c 'import json;print(json.load(open("/tmp/sealqc_created.json"))["session_id"])')
echo "session_id=$SID"

say "5) 武装工位 B 的下一步中断"
curl -fsS -X POST "$BASE_URL/sessions/$SID/faults" -H 'Content-Type: application/json' \
  -d '{"station": 1, "reason": "curl 演练注入"}' | "$PY" -m json.tool

say "6) 第一次执行步 -> 期望 409（中断，状态停在步前）"
set +e
curl -sS -o /tmp/sealqc_409.json -w "HTTP %{http_code}\n" -X POST "$BASE_URL/sessions/$SID/steps"
set -e
"$PY" - <<'PYEOF'
import json
d = json.load(open("/tmp/sealqc_409.json"))["detail"]
print("error:", d["error"], "| station:", d["station"], "| attempt:", d["attempt_step"])
st = d["session_state"]
print("步前状态保留 -> step:", st["step"],
      "weights:", {k: round(v, 6) for k, v in st["weights"].items()},
      "cursors:", [c["position"] for c in st["cursors"]], "status:", st["status"])
print("retry hint:", d["retry"])
PYEOF

say "7) 再查会话确认回滚"
curl -fsS "$BASE_URL/sessions/$SID" -o /tmp/sealqc_state.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_state.json"));print("step=",d["step"],"status=",d["status"],"cursors=",[c["position"] for c in d["cursors"]],"weights=",d["weights"])'

say "8) 重试原步 -> 期望 200（同一批 [0:4]，有效样本 8）"
curl -fsS -X POST "$BASE_URL/sessions/$SID/steps" -o /tmp/sealqc_retry.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_retry.json"));print("committed step=",d["step"],"total_valid=",d["total_valid"],"station_valid=",[s["valid_samples"] for s in d["stations"]],"weights_after=",{k:round(v,4) for k,v in d["weights_after"].items()})'

say "9) 连续跑完剩余步"
curl -fsS -X POST "$BASE_URL/sessions/$SID/run" -H 'Content-Type: application/json' \
  -d '{"max_steps": 10}' -o /tmp/sealqc_run.json
"$PY" -c 'import json;d=json.load(open("/tmp/sealqc_run.json"));print("completed=",d["completed"],"steps_executed=",d["steps_executed"],"final step=",d["session"]["step"])'

say "演练完成。Swagger UI: $BASE_URL/docs"
