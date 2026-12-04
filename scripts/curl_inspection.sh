#!/usr/bin/env bash
# 送检（定点整数控制器）命令行演练：
#   1) 一键 /demo/inspection-triage：直接判定 / 临界转人工 / 服务端复算 / 读图失败 / i32 越界
#   2) 从报告取会话 ID 与照片路径，手工调用 POST /sessions/{id}/inspections
#   3) 演示 step 未提交 -> 400、未知会话 -> 404
#
# 用法（Docker Compose 起服务后，在宿主机或容器内执行均可；路径是服务端视角路径）：
#   BASE_URL=http://localhost:8000 DATA_PREFIX=/data bash scripts/curl_inspection.sh
# 本机直接跑 uvicorn 时：
#   BASE_URL=http://127.0.0.1:8000 DATA_PREFIX=$PWD/data bash scripts/curl_inspection.sh
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
DATA_PREFIX="${DATA_PREFIX:-/data}"
PY="${PYTHON:-python3}"
TMP_DIR="${TMP_DIR:-/tmp}"

say() { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }

say "1) 健康检查"
curl -fsS "$BASE_URL/health"; echo

say "2) 一键送检分拣全路径 POST /demo/inspection-triage"
curl -fsS -X POST "$BASE_URL/demo/inspection-triage" -o "$TMP_DIR/sealqc_triage.json"
"$PY" - "$TMP_DIR" <<'PYEOF'
import json, os, sys
tmp = sys.argv[1]
d = json.load(open(os.path.join(tmp, "sealqc_triage.json")))
print("session_id:", d["session_id"])
print("counts:", d["summary"])
print("verification:")
for k, v in d["verification"].items():
    print(f"  [{'OK' if v else 'FAIL'}] {k}")
print("\ncase matrix:")
for c in d["case_matrix"]:
    print(f"  {c['case_id']:42s} {c['disposition']:18s} "
          f"{str(c['reason_code']):38s} verdict={c['integer_verdict']} "
          f"score={c['integer_score']} srv={c['server_verdict']}")
print("\npinning identical:", d["pinning_check"]["identical_integer_parameters_and_score"])
print("critical photo:", d["critical_fixture"]["path"])
PYEOF

# 从 demo 报告中提取后续手工调用要用的字段
"$PY" - "$TMP_DIR" <<'PYEOF'
import json, os, sys
tmp = sys.argv[1]
d = json.load(open(os.path.join(tmp, "sealqc_triage.json")))
m = {c["case_id"]: c for c in d["case_matrix"]}
sid = d["session_id"]
direct = m["01_direct_intact_step1"]["photo_path"]
critical = d["critical_fixture"]["path"]
unread = m["05_unreadable_notpng"]["photo_path"]
with open(os.path.join(tmp, "sealqc_insp_sid.txt"), "w") as f:
    f.write(sid)
cases = {
    "direct": {"step": 1, "path": direct, "fallback": "manual"},
    "critical_manual": {"step": 1, "path": critical, "fallback": "manual"},
    "critical_recompute": {"step": 1, "path": critical, "fallback": "recompute"},
    "unreadable": {"step": 1, "path": unread},
    "overflow": {"step": 1, "path": direct, "fallback": "manual",
                 "feature_scale": 200000, "weight_scale": 20000},
    "step_not_committed": {"step": 99, "path": direct},
}
for name, body in cases.items():
    with open(os.path.join(tmp, f"sealqc_insp_{name}.json"), "w") as f:
        json.dump(body, f, ensure_ascii=False)
print("request bodies written to", os.path.join(tmp, "sealqc_insp_*.json"))
PYEOF

SID="$(cat "$TMP_DIR/sealqc_insp_sid.txt")"

summarize() {
  "$PY" - "$1" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
if "detail" in d and isinstance(d["detail"], dict) and "error" in d["detail"]:
    print("  HTTP-error:", d["detail"]["error"], "-", d["detail"].get("message", d["detail"].get("hint", "")))
    raise SystemExit
print("  disposition :", d.get("disposition"), "| destination:", d.get("destination"))
print("  route_path  :", d.get("route_path"))
iv = d.get("integer_verdict")
ctrl = d.get("controller") or {}
g = d.get("guarantee")
if iv:
    print("  integer     :", iv["verdict_zh"], f"(code={iv['code']}) score={iv['score']}")
    print("  controller  : all_i32_ok=", ctrl.get("all_multiply_add_results_within_int32"),
          " ops=", len(ctrl.get("ops", [])))
if g:
    print("  guarantee   :", g["guaranteed_same_verdict_as_float_model"], "|", g["criterion"])
sr = d.get("server_recompute")
if sr:
    print("  server float:", sr["verdict_zh"], f"logit={sr['logit']:+.6f} p_broken={sr['probability_broken']:.6f}")
if d.get("reason_code"):
    print("  reason_code :", d["reason_code"])
    print("  reason      :", str(d.get("reason"))[:220])
print("  artifact    :", d.get("artifact"))
PYEOF
}

for name in direct critical_manual critical_recompute unreadable overflow; do
  say "3) POST /sessions/$SID/inspections  [$name]"
  set +e
  code="$(curl -sS -o "$TMP_DIR/sealqc_insp_resp_$name.json" -w '%{http_code}' \
    -X POST "$BASE_URL/sessions/$SID/inspections" \
    -H 'Content-Type: application/json' --data @"$TMP_DIR/sealqc_insp_$name.json")"
  set -e
  echo "  HTTP $code"
  summarize "$TMP_DIR/sealqc_insp_resp_$name.json"
done

say "4) 错误路径：step=99（已提交 4 步）期望 400 step_not_committed"
set +e
code="$(curl -sS -o "$TMP_DIR/sealqc_insp_resp_step99.json" -w '%{http_code}' \
  -X POST "$BASE_URL/sessions/$SID/inspections" -H 'Content-Type: application/json' \
  --data @"$TMP_DIR/sealqc_insp_step_not_committed.json")"
set -e
echo "  HTTP $code"; summarize "$TMP_DIR/sealqc_insp_resp_step99.json"

say "5) 错误路径：未知会话期望 404"
curl -sS -o "$TMP_DIR/sealqc_insp_resp_404.json" -w "  HTTP %{http_code}\n" \
  -X POST "$BASE_URL/sessions/no-such-session/inspections" \
  -H 'Content-Type: application/json' -d '{"step":1,"path":"'"$DATA_PREFIX"'/x.png"}'
summarize "$TMP_DIR/sealqc_insp_resp_404.json" || true

say "演练完成。Swagger UI: $BASE_URL/docs （标签「送检·定点控制器」与「内置样例」）"
