#!/usr/bin/env python3
"""端到端自测：坏图处理 + 中断回滚重试 + FastAPI 路由（含 /docs 与 OpenAPI）。

直接运行（仓库根目录）：
    python scripts/self_test.py
依赖：fastapi uvicorn numpy pillow httpx（见 requirements.txt）。
可通过环境变量 SEAL_QC_DATA_DIR 指定样例目录；默认使用临时目录。

退出码 0 = 全部通过；非 0 = 有用例失败。
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

# 让脚本无论从哪里启动都能 import 到仓库内的 app 包
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

# 自测一律使用独立临时数据目录，避免污染仓库 ./data（除非外部已指定）
_DATA_DIR = os.environ.get("SEAL_QC_DATA_DIR") or tempfile.mkdtemp(prefix="sealqc-selftest-")
os.environ["SEAL_QC_DATA_DIR"] = _DATA_DIR


def main() -> int:
    failures: list[tuple[str, str]] = []
    passed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal passed
        if cond:
            passed += 1
            print(f"  PASS  {name}")
        else:
            failures.append((name, detail))
            print(f"  FAIL  {name}  :: {detail}")

    print(f"== 数据目录: {_DATA_DIR}")

    # 延迟导入，确保上面的环境变量先生效
    from app.demo import run_bad_images_demo, run_interrupt_retry_demo
    from app.engine import StationInterrupted, arm_fault, create_session, execute_step
    from app.model import weights_to_dict, transform_features
    from app.imaging import UnreadableImageError, read_gray_features
    from app.samples import ensure_scenario
    from app.schemas import SessionCreate
    from app.fixedpoint import (
        INT32_MAX,
        INT32_MIN,
        Int32OverflowError,
        SimulatedInt32Controller,
        checked_i32_add,
        checked_i32_mul,
        guarantee_for_values,
        quantize_plan,
        round_half_up,
        select_safe_plan,
    )
    from app.inspection import StepNotCommitted, run_inspection
    from app.inspection_demo import run_inspection_triage_demo

    # ------------------------------------------------------------------
    # 1) 坏图内置场景（引擎编排，与 HTTP demo 同一代码路径）
    # ------------------------------------------------------------------
    print("\n[1] 坏图场景 run_bad_images_demo")
    bad = run_bad_images_demo(_DATA_DIR)

    pvc = [(item["step"], item["total_valid"]) for item in bad["per_step_valid_counts"]]
    check("各步有效样本数 = [(1,8),(2,4),(3,0),(4,8)]",
          pvc == [(1, 8), (2, 4), (3, 0), (4, 8)], f"实际 {pvc}")

    check("共 4 个提交步且最终 completed",
          bad["status"] == "completed" and bad["summary"]["committed_steps"] == 4,
          f"status={bad['status']} steps={bad['summary']['committed_steps']}")

    check("读不出的图共 12 张（每工位 6 张）并全部回传",
          len(bad["unreadable"]) == 12 and len(bad["unreadable_filenames"]) == 12,
          f"实际 {len(bad['unreadable'])}")

    expected_names = {
        "a_unread_notpng_01.png", "a_unread_trunc_01.png", "a_unread_empty_01.png",
        "a_unread_notpng_02.png", "a_unread_trunc_02.png", "a_unread_notpng_03.png",
        "b_unread_notpng_01.png", "b_unread_trunc_01.png", "b_unread_empty_01.png",
        "b_unread_trunc_02.png", "b_unread_notpng_02.png", "b_unread_trunc_03.png",
    }
    actual_names = set(bad["unreadable_filenames"])
    check("坏图文件名覆盖全部植入样例", expected_names.issubset(actual_names),
          f"缺少 {sorted(expected_names - actual_names)}")

    check("每条坏图记录都有非空原因且路径以 .png 结尾",
          all(u["reason"] and u["path"].endswith(".png") for u in bad["unreadable"]),
          str([(u["filename"], u["reason"]) for u in bad["unreadable"]][:3]))

    step3 = bad["steps"][2]
    check("第 3 步两批均无有效样本 -> skipped_update=True",
          step3["step"] == 3 and step3["total_valid"] == 0 and step3["skipped_update"] is True,
          str(step3.get("skipped_update")))

    w2_after = bad["steps"][1]["weights_after"]
    check("零有效步不改变权重（第2步后 == 第3步前 == 第3步后）",
          step3["weights_before"] == w2_after and step3["weights_after"] == w2_after,
          f"w2={w2_after} w3before={step3['weights_before']} w3after={step3['weights_after']}")

    final_w = bad["final_weights"]
    check("权重已从全 0 初始化发生更新",
          any(abs(final_w[k]) > 1e-9 for k in ("w_mean", "w_var", "bias")),
          str(final_w))

    acc = bad["evaluation"]["accuracy"]
    check(f"最终模型在 20 张可读样本上准确率 >= 0.9（实际 {acc}）", acc >= 0.9,
          f"confusion={bad['evaluation']['confusion']} errors={bad['evaluation']['misclassified']}")

    # 直接验证坏文件确实被图像层判为不可读，且缺失路径也走同一通道
    sample_bad_path = bad["unreadable"][0]["path"]
    try:
        read_gray_features(sample_bad_path)
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("坏图路径调用 read_gray_features 抛 UnreadableImageError",
              exc.path == sample_bad_path and bool(exc.reason), str(exc))

    try:
        read_gray_features(Path(_DATA_DIR) / "does_not_exist.png")
        check("缺失 PNG 抛 UnreadableImageError", False, "未抛异常")
    except UnreadableImageError as exc:
        check("缺失 PNG 抛 UnreadableImageError 且回传路径",
              "does_not_exist.png" in exc.path, str(exc))

    # 其余照片确实继续训练：第 4 步（在全坏窗口之后）仍有 8 个有效样本
    step4 = bad["steps"][3]
    check("全坏窗口之后的第 4 步继续训练且有效样本=8",
          step4["total_valid"] == 8 and step4["skipped_update"] is False,
          f"total_valid={step4['total_valid']}")

    # ------------------------------------------------------------------
    # 2) 中断重试内置场景（编排级核对）
    # ------------------------------------------------------------------
    print("\n[2] 中断重试场景 run_interrupt_retry_demo")
    ir = run_interrupt_retry_demo(_DATA_DIR)
    v = ir["verification"]
    for key in (
        "interrupt_was_raised",
        "weights_unchanged_after_interrupt",
        "cursors_unchanged_after_interrupt",
        "step_count_unchanged_after_interrupt",
        "retry_used_same_pre_step_weights_and_windows",
        "final_status_completed",
    ):
        check(f"verification.{key} == True", v.get(key) is True, f"value={v.get(key)!r}")
    check("中断工位=1 且发生在第 2 次尝试",
          v["interrupted_station"] == 1 and v["interrupted_attempt_step"] == 2, str(v))
    ir_pvc = [(item["step"], item["total_valid"]) for item in ir["per_step_valid_counts"]]
    check("中断场景各提交步有效数 = [(1,8),(2,8),(3,8)]",
          ir_pvc == [(1, 8), (2, 8), (3, 8)], f"实际 {ir_pvc}")
    phases = [t["phase"] for t in ir["timeline"]]
    check("时间线包含 中断失败 与 重试提交 两个阶段",
          "step_2_first_attempt_interrupted" in phases and "step_2_retry_committed" in phases,
          str(phases))

    # ------------------------------------------------------------------
    # 3) 引擎级精确复现：手动武装故障 -> 中断 -> 核心状态不变 -> 重试同窗口
    # ------------------------------------------------------------------
    print("\n[3] 引擎级中断回滚/重试")
    spec_ir = ensure_scenario(_DATA_DIR, "interrupt_retry")
    session = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0, name="selftest-manual"
    ))
    r1 = execute_step(session)
    core_after_step1 = {
        "step": session.step,
        "weights": weights_to_dict(session.weights),
        "cursors": list(session.cursor),
    }
    check("手动流程第 1 步提交：step=1, 游标 [4,4]",
          session.step == 1 and session.cursor == [4, 4], str(session.cursor))

    fault_view = arm_fault(session, station=1, at_attempt=2, reason="selftest 注入")
    check("故障已武装到 station=1 attempt=2",
          fault_view["station"] == 1 and fault_view["at_attempt"] == 2 and fault_view["fired"] is False,
          str(fault_view))

    raised = None
    try:
        execute_step(session)
    except StationInterrupted as exc:
        raised = exc
    check("第 2 步首次尝试抛出 StationInterrupted(station=1, attempt=2)",
          raised is not None and raised.station == 1 and raised.attempt == 2,
          str(raised))

    check("中断后步数仍为 1", session.step == 1, f"step={session.step}")
    check("中断后两边游标仍为 [4,4]", session.cursor == [4, 4], str(session.cursor))
    check("中断后权重等于第 1 步后权重",
          weights_to_dict(session.weights) == core_after_step1["weights"], "")
    check("一次性故障已消耗（fired=True），重试不再中断",
          session.fault is not None and session.fault["fired"] is True, str(session.fault))
    check("会话状态标记为 interrupted", session.status == "interrupted", session.status)

    r2 = execute_step(session)  # 重试原步
    check("重试成功提交为第 2 步", r2.step == 2 and session.status in ("ready", "completed"),
          f"step={r2.step} status={session.status}")
    check("重试使用步前同一权重（weights_before 等于第1步后权重）",
          r2.weights_before == core_after_step1["weights"],
          f"{r2.weights_before} vs {core_after_step1['weights']}")
    check("重试两边窗口起点都是 4（与失败尝试同一批）",
          [s.cursor_before for s in r2.stations] == [4, 4],
          str([s.cursor_before for s in r2.stations]))
    check("重试第 2 步两批共 8 个有效样本", r2.total_valid == 8, f"total={r2.total_valid}")

    tail = execute_step(session)
    check("第 3 步后两份清单耗尽 -> completed",
          tail.step == 3 and session.status == "completed" and session.cursor == [12, 12],
          f"step={session.step} status={session.status} cursor={session.cursor}")

    # 持久故障（fire_once=False）应能重复触发
    session2 = create_session(SessionCreate(
        manifests=spec_ir["manifests"], batch_cap=4, learning_rate=1.0
    ))
    arm_fault(session2, station=0, at_attempt=1, fire_once=False, reason="persistent")
    for _ in range(2):
        try:
            execute_step(session2)
            check("持久故障每次尝试都中断", False, "未中断")
        except StationInterrupted:
            pass
    check("持久故障连续两次尝试均中断且状态始终步前（step=0, 游标[0,0]）",
          session2.step == 0 and session2.cursor == [0, 0] and session2.status == "interrupted",
          f"step={session2.step} cursor={session2.cursor}")

    # ------------------------------------------------------------------
    # 4) FastAPI 路由 / /docs / OpenAPI（TestClient 走完整 ASGI）
    # ------------------------------------------------------------------
    print("\n[4] FastAPI HTTP 接口（TestClient）")
    try:
        from fastapi.testclient import TestClient
        from app.main import app
    except ImportError as exc:
        check("TestClient 可用（安装 httpx）", False, f"ImportError: {exc}")
        _summary(passed, failures)
        return 1

    with TestClient(app) as client:
        r = client.get("/health")
        check("GET /health -> 200 status=ok", r.status_code == 200 and r.json().get("status") == "ok",
              f"{r.status_code} {r.text[:200]}")

        r = client.get("/docs")
        check("GET /docs -> 200 HTML Swagger 页面",
              r.status_code == 200 and "text/html" in r.headers.get("content-type", "")
              and b"swagger" in r.content.lower(), f"{r.status_code}")

        r = client.get("/openapi.json")
        paths = r.json().get("paths", {}) if r.status_code == 200 else {}
        check("OpenAPI 包含全部关键路径（含送检 API）",
              all(p in paths for p in (
                  "/sessions", "/sessions/{session_id}/steps", "/sessions/{session_id}/run",
                  "/sessions/{session_id}/faults", "/sessions/{session_id}/interrupt",
                  "/sessions/{session_id}/inspections", "/inspections",
                  "/demo/bad-images", "/demo/interrupt-retry", "/demo/inspection-triage",
                  "/demo/scenarios", "/meta")),
              str(sorted(paths)))

        r = client.get("/demo/scenarios")
        scenario_keys = [s.get("key") for s in r.json().get("scenarios", [])] if r.status_code == 200 else []
        check("GET /demo/scenarios 返回三个内置场景（含 inspection_triage）",
              r.status_code == 200
              and scenario_keys == ["bad_images", "interrupt_retry", "inspection_triage"],
              str(scenario_keys))

        r = client.post("/demo/bad-images")
        check("POST /demo/bad-images -> 200 且回传 12 个坏文件名",
              r.status_code == 200 and len(r.json().get("unreadable_filenames", [])) == 12,
              f"{r.status_code} {r.text[:300]}")

        r = client.post("/demo/interrupt-retry")
        body = r.json() if r.status_code == 200 else {}
        check("POST /demo/interrupt-retry -> 200 且回滚/重试校验全 True",
              r.status_code == 200 and all(body.get("verification", {}).get(k) is True for k in (
                  "weights_unchanged_after_interrupt",
                  "cursors_unchanged_after_interrupt",
                  "retry_used_same_pre_step_weights_and_windows",
                  "final_status_completed")),
              f"{r.status_code} {r.text[:400]}")

        # 手工 API 流程：创建 -> 武装下一步中断 -> 步返回 409 -> 状态未变 -> 重试 200 -> run 完成
        r = client.post("/sessions", json={
            "manifests": spec_ir["manifests"], "batch_cap": 4, "learning_rate": 1.0,
        })
        check("POST /sessions -> 200", r.status_code == 200, f"{r.status_code} {r.text[:300]}")
        sid = r.json()["session_id"]

        r = client.post(f"/sessions/{sid}/faults", json={"station": 1})
        check("POST /faults 武装下一步(attempt=1)工位B中断 -> 200",
              r.status_code == 200 and r.json()["fault"]["at_attempt"] == 1, r.text[:300])

        r = client.post(f"/sessions/{sid}/steps")
        check("首次 POST /steps -> 409 station_interrupted",
              r.status_code == 409 and r.json()["detail"]["error"] == "station_interrupted"
              and r.json()["detail"]["attempt_step"] == 1, f"{r.status_code} {r.text[:400]}")

        st = client.get(f"/sessions/{sid}").json()
        check("409 后 GET 会话：step=0、权重全 0、游标 [0,0]、status=interrupted",
              st["step"] == 0 and all(abs(st["weights"][k]) < 1e-12 for k in ("w_mean", "w_var", "bias"))
              and [c["position"] for c in st["cursors"]] == [0, 0]
              and st["status"] == "interrupted", str({k: st.get(k) for k in ("step", "weights", "cursors", "status")}))

        r = client.post(f"/sessions/{sid}/steps")
        check("重试 POST /steps -> 200 且提交第 1 步、有效样本 8",
              r.status_code == 200 and r.json()["step"] == 1 and r.json()["total_valid"] == 8,
              f"{r.status_code} {r.text[:400]}")

        r = client.post(f"/sessions/{sid}/run", json={"max_steps": 10})
        check("POST /run -> 200 且跑完 3 步 completed",
              r.status_code == 200 and r.json()["completed"] is True and r.json()["session"]["step"] == 3,
              f"{r.status_code} {r.text[:300]}")

        # 便捷 /interrupt 接口（新会话）
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"], "batch_cap": 4})
        sid2 = r.json()["session_id"]
        r = client.post(f"/sessions/{sid2}/interrupt", json={"station": 0})
        check("POST /interrupt 武装工位0 -> 200", r.status_code == 200, r.text[:200])
        r = client.post(f"/sessions/{sid2}/steps")
        check("被中断的步 -> 409 且 station=0",
              r.status_code == 409 and r.json()["detail"]["station"] == 0, f"{r.status_code}")
        r = client.post(f"/sessions/{sid2}/steps")
        check("中断后重试 -> 200", r.status_code == 200 and r.json()["step"] == 1, f"{r.status_code} {r.text[:200]}")

        # 参数校验
        r = client.post("/sessions", json={"manifests": spec_ir["manifests"][:1]})
        check("只给一份清单 -> 422", r.status_code == 422, f"{r.status_code}")

        bad_label_body = {
            "manifests": [
                {"name": "x", "entries": [{"path": "/data/x.png", "label": "未知标签"}]},
                spec_ir["manifests"][1],
            ]
        }
        r = client.post("/sessions", json=bad_label_body)
        check("非法标签 -> 422", r.status_code == 422, f"{r.status_code}")

        r = client.get("/sessions/does-not-exist")
        check("未知会话 GET -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/steps")
        check("未知会话 STEP -> 404", r.status_code == 404, f"{r.status_code}")
        r = client.post("/sessions/does-not-exist/faults", json={"station": 0})
        check("未知会话 FAULTS -> 404", r.status_code == 404, f"{r.status_code}")

        # station_a/station_b 别名写法也应可用
        r = client.post("/sessions", json={
            "station_a": spec_ir["manifests"][0],
            "station_b": spec_ir["manifests"][1],
            "batch_cap": 2,
        })
        check("station_a/station_b 成对别名创建 -> 200", r.status_code == 200, f"{r.status_code} {r.text[:200]}")

        # ------------------------------------------------------------------
        # 4b) 送检 API（定点整数控制器）走完整 HTTP ASGI
        # ------------------------------------------------------------------
        print("\n[4b] 送检 API（HTTP）")
        r = client.post("/demo/inspection-triage")
        tri = r.json() if r.status_code == 200 else {}
        check("POST /demo/inspection-triage -> 200", r.status_code == 200, f"{r.status_code} {r.text[:400]}")
        check("triage 报告 9 项 verification 全部 True",
              tri.get("summary", {}).get("verification_all_true") is True
              and all(tri.get("verification", {}).values()),
              str(tri.get("verification")))
        tri_sid = tri.get("session_id", "")
        matrix = {c["case_id"]: c for c in tri.get("case_matrix", [])}
        check("triage 矩阵覆盖 5 直接 / 4 转人工 / 1 复算",
              tri.get("summary", {}).get("integer_direct") == 5
              and tri.get("summary", {}).get("manual_review") == 4
              and tri.get("summary", {}).get("server_recompute") == 1,
              str(tri.get("summary")))
        check("triage 含临界 PNG 落盘路径",
              bool(tri.get("critical_fixture", {}).get("path", "").endswith("tri_critical_boundary_step1.png")),
              str(tri.get("critical_fixture", {}).get("path")))

        c01 = tri["cases"][0]["result"]
        direct_path = c01["image"]["path"]
        crit_path = tri["critical_fixture"]["path"]
        unread_path = next(c["result"]["image"]["path"] for c in tri["cases"]
                           if c["case_id"] == "05_unreadable_notpng")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 1, "path": direct_path})
        body = r.json() if r.status_code == 200 else {}
        check("会话内送检 明确完好 -> 200 integer_direct/intact",
              r.status_code == 200 and body.get("disposition") == "integer_direct"
              and body["integer_verdict"]["verdict"] == "intact"
              and body["controller"]["all_multiply_add_results_within_int32"] is True,
              f"{r.status_code} {r.text[:400]}")
        check("HTTP 复检与 demo 同参数结果一致（同一步权重+自动尺度）",
              body.get("controller", {}).get("score") == c01["controller"]["score"]
              and body["fixed_point"]["coefficient_quant"] == c01["fixed_point"]["coefficient_quant"],
              f"{body.get('controller', {}).get('score')} vs {c01['controller']['score']}")
        check("响应返回工件去向与所用路径",
              body.get("destination") == "sorting_controller_auto"
              and body.get("route_path") == "integer_fixed_point_controller"
              and body["artifact"]["destination"] == "sorting_controller_auto"
              and body["artifact"]["photo_path"] == direct_path,
              str({k: body.get(k) for k in ("destination", "route_path", "artifact")}))

        r = client.post("/inspections", json={
            "session_id": tri_sid, "step": 4,
            "path": matrix["10_direct_broken_step4"]["photo_path"],
        })
        body = r.json() if r.status_code == 200 else {}
        check("顶层 POST /inspections（session_id 在 body）-> 200 直接判破损",
              r.status_code == 200 and body.get("disposition") == "integer_direct"
              and body["integer_verdict"]["verdict"] == "broken",
              f"{r.status_code} {r.text[:300]}")

        r = client.post(f"/sessions/{tri_sid}/inspect",
                        json={"step": 1, "path": direct_path})
        check("别名 /sessions/{id}/inspect -> 200", r.status_code == 200, f"{r.status_code}")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 1, "path": crit_path, "fallback": "manual"})
        body = r.json() if r.status_code == 200 else {}
        check("临界照片 manual -> 200 manual_review/quantization_margin_insufficient",
              r.status_code == 200 and body.get("disposition") == "manual_review"
              and body.get("reason_code") == "quantization_margin_insufficient"
              and body.get("server_recompute") is None
              and body["guarantee"]["guaranteed_same_verdict_as_float_model"] is False
              and bool(body.get("reason")),
              f"{r.status_code} {r.text[:500]}")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 1, "path": crit_path, "fallback": "recompute"})
        body = r.json() if r.status_code == 200 else {}
        sr = body.get("server_recompute") or {}
        check("临界照片 recompute -> 200 server_recompute 且含原模型 logit/概率",
              r.status_code == 200 and body.get("disposition") == "server_recompute"
              and sr.get("computed") is True and isinstance(sr.get("logit"), float)
              and 0.0 <= sr.get("probability_broken", -1) <= 1.0
              and sr.get("verdict") in ("intact", "broken"),
              f"{r.status_code} {r.text[:500]}")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 1, "path": unread_path})
        body = r.json() if r.status_code == 200 else {}
        check("读图失败 -> 200 manual_review/image_unreadable 且原因非空",
              r.status_code == 200 and body.get("disposition") == "manual_review"
              and body.get("reason_code") == "image_unreadable"
              and body["image"].get("readable") is False
              and bool(body["image"].get("reason")),
              f"{r.status_code} {r.text[:400]}")

        r = client.post(f"/sessions/{tri_sid}/inspections", json={
            "step": 1, "path": direct_path,
            "feature_scale": 200000, "weight_scale": 20000,
        })
        body = r.json() if r.status_code == 200 else {}
        ovf_ops = (body.get("controller") or {}).get("ops", [])
        check("超大尺度 -> 200 manual_review/int32_overflow 且轨迹含越界运算",
              r.status_code == 200 and body.get("disposition") == "manual_review"
              and body.get("reason_code") == "int32_overflow"
              and (body.get("controller") or {}).get("all_multiply_add_results_within_int32") is False
              and any(op.get("within_int32") is False for op in ovf_ops),
              f"{r.status_code} {r.text[:500]}")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 99, "path": direct_path})
        check("送检未提交步号 step=99 -> 400 step_not_committed 并回传已提交步数",
              r.status_code == 400 and r.json()["detail"]["error"] == "step_not_committed"
              and r.json()["detail"]["committed_steps"] == 4, f"{r.status_code} {r.text[:300]}")

        r = client.post("/sessions/does-not-exist/inspections",
                        json={"step": 1, "path": direct_path})
        check("未知会话送检 -> 404", r.status_code == 404, f"{r.status_code}")

        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 1, "path": direct_path, "feature_scale": 100})
        check("只给一个尺度 -> 422", r.status_code == 422, f"{r.status_code}")
        r = client.post(f"/sessions/{tri_sid}/inspections",
                        json={"step": 0, "path": direct_path})
        check("step=0 -> 422", r.status_code == 422, f"{r.status_code}")

        st = client.get(f"/sessions/{tri_sid}").json()
        check("GET 会话包含 inspections 送检记录（>=12 条）",
              len(st.get("inspections", [])) >= 12
              and all("disposition" in rec and "full_result" in rec for rec in st["inspections"]),
              f"count={len(st.get('inspections', []))}")

    # ------------------------------------------------------------------
    # 5) 定点控制器 / 量化保证：临界分数与 i32 乘加越界的精确自测
    # ------------------------------------------------------------------
    print("\n[5] 定点 i32 控制器与量化误差保证（单元 + 性质测试）")

    # 5.1 i32 边界常量与逐条检查
    check("INT32 范围常量正确", INT32_MIN == -2147483648 and INT32_MAX == 2147483647,
          f"{INT32_MIN}..{INT32_MAX}")
    trace: list = []
    p = checked_i32_mul(46340, 46340, "boundary_mul", trace)
    check("46340^2=2147395600 落在 i32 内（最大可表示平方因子）",
          p == 2147395600 and trace[-1]["within_int32"] is True, str(p))
    overflow_caught = False
    overflow_detail = ""
    try:
        checked_i32_mul(46341, 46341, "over_boundary_mul", [])
    except Int32OverflowError as exc:
        overflow_detail = f"attempted={exc.attempted_result} op={exc.op}"
        overflow_caught = exc.attempted_result == 2147488281 and exc.op == "mul"
    check("46341^2=2147488281 越界 -> Int32OverflowError(mul)", overflow_caught, overflow_detail)

    check("i32_add(INT32_MAX,0) 合法", checked_i32_add(INT32_MAX, 0, "max+0", []) == INT32_MAX, "")
    add_ovf = False
    try:
        checked_i32_add(INT32_MAX, 1, "max+1", [])
    except Int32OverflowError as exc:
        add_ovf = exc.attempted_result == INT32_MAX + 1 and exc.op == "add"
    check("i32_add(INT32_MAX,1) 越界 -> Int32OverflowError(add)", add_ovf, "")
    add_under = False
    try:
        checked_i32_add(INT32_MIN, -1, "min-1", [])
    except Int32OverflowError as exc:
        add_under = exc.attempted_result == INT32_MIN - 1
    check("i32_add(INT32_MIN,-1) 下溢 -> Int32OverflowError", add_under, "")

    # 5.2 舍入的量化残差界
    import random as _random
    rng = _random.Random(20261204)
    round_ok = True
    for _ in range(2000):
        x = rng.uniform(-100, 100)
        s = rng.choice([1, 2, 7, 64, 256, 1024])
        q = round_half_up(x, s)
        if abs(q - x * s) > 0.5 + 1e-9:
            round_ok = False
            break
    check("round_half_up 对 2000 个随机值满足 |q-x*S|<=0.5", round_ok, "")
    check("round_half_up 半值处理确定（0.5*1->1, -0.5*1->0 向+∞）",
          round_half_up(0.5, 1) == 1 and round_half_up(-0.5, 1) == 0, "")

    # 5.3 手算定点样例：w_mean=0.1, z_mean=1.0, Sf=Sw=100 -> A=1000, Q=10000
    w_hand = {"w_mean": 0.1, "w_var": 0.0, "bias": 0.0}
    z_hand = [1.0, 0.0]
    plan_hand = quantize_plan(w_hand, z_hand, 100, 100)
    run_hand = SimulatedInt32Controller(
        plan_hand.w_mean_q, plan_hand.w_var_q, plan_hand.bias_q
    ).score(plan_hand.z_mean_q, plan_hand.z_var_q)
    g_hand = guarantee_for_values(w_hand, z_hand, plan_hand, run_hand)
    check("手算定点：wq=10,zq=100,bq=0,Q=10000,A=1000,重建 logit=0.1",
          (plan_hand.w_mean_q, plan_hand.z_mean_q, plan_hand.bias_q,
           plan_hand.output_scale, run_hand.score) == (10, 100, 0, 10000, 1000)
          and abs(run_hand.score / plan_hand.output_scale - 0.1) < 1e-12
          and run_hand.verdict_code == 1, str(plan_hand.to_dict()))
    check("手算样例保证成立（1000 > Dmax+guard）",
          g_hand.guaranteed_same_verdict is True, g_hand.criterion)

    # 5.4 控制器真实执行乘法越界并保留轨迹
    ctrl_ovf_trace = None
    try:
        SimulatedInt32Controller(50000, 0, 0).score(50000, 0)
    except Int32OverflowError as exc:
        ctrl_ovf_trace = exc
    check("控制器 (50000*50000) 第一次乘法即越界且轨迹记录失败运算",
          ctrl_ovf_trace is not None and ctrl_ovf_trace.op == "mul"
          and ctrl_ovf_trace.attempted_result == 2_500_000_000
          and ctrl_ovf_trace.trace[-1]["within_int32"] is False,
          str(ctrl_ovf_trace))

    # 加法越界发生在 bias 累加步
    add_bias_ovf = None
    try:
        SimulatedInt32Controller(1, 0, INT32_MAX).score(1, 0)
    except Int32OverflowError as exc:
        add_bias_ovf = exc
    check("控制器 bias 累加导致加法越界（轨迹含 2 乘 + 2 加，失败的是第 4 条）",
          add_bias_ovf is not None and add_bias_ovf.op == "add"
          and add_bias_ovf.name == "acc + bias_q"
          and len(add_bias_ovf.trace) == 4
          and add_bias_ovf.trace[-1]["within_int32"] is False,
          str(add_bias_ovf.to_dict() if add_bias_ovf else None))

    # 5.5 临界分数：整数分落在误差界内 -> 保证不成立（必须转检）
    w_crit = {"w_mean": 1.0, "w_var": 0.0, "bias": 0.0}
    z_crit = [1e-6, 0.0]
    plan_crit = quantize_plan(w_crit, z_crit, 1, 1)
    run_crit = SimulatedInt32Controller(
        plan_crit.w_mean_q, plan_crit.w_var_q, plan_crit.bias_q
    ).score(plan_crit.z_mean_q, plan_crit.z_var_q)
    g_crit = guarantee_for_values(w_crit, z_crit, plan_crit, run_crit)
    check("临界分数 A=0 且 Dmax>0 -> guarantee=False（转人工判据）",
          run_crit.score == 0 and g_crit.guaranteed_same_verdict is False
          and g_crit.bound_integer_units > 1.0, g_crit.criterion)

    # 高尺度把同一真实点推到界外 -> 保证成立
    plan_far = quantize_plan(w_crit, [2.0, 0.0], 1000, 1)
    run_far = SimulatedInt32Controller(
        plan_far.w_mean_q, plan_far.w_var_q, plan_far.bias_q
    ).score(plan_far.z_mean_q, plan_far.z_var_q)
    g_far = guarantee_for_values(w_crit, [2.0, 0.0], plan_far, run_far)
    check("远离阈值且尺度充足 -> guarantee=True（|A|=2000 > Dmax≈1001.5）",
          g_far.guaranteed_same_verdict is True and run_far.score == 2000, g_far.criterion)

    # 5.6 性质测试：2000 组随机权重/特征/尺度，凡保证成立则整数判级必与浮点模型同号，
    #     且 |A - Q*L_float| 不超过保守界（允许浮点核算微小余量）
    prop_rng = _random.Random(99887766)
    prop_checked = 0
    prop_guaranteed = 0
    prop_violations: list = []
    for _ in range(2000):
        w = {"w_mean": prop_rng.uniform(-4, 4),
             "w_var": prop_rng.uniform(-4, 4),
             "bias": prop_rng.uniform(-2, 2)}
        z = [prop_rng.uniform(-3, 3), prop_rng.uniform(-3, 3)]
        sf = prop_rng.choice([1, 2, 8, 64, 256, 1024])
        sw = prop_rng.choice([1, 2, 8, 64, 256, 1024])
        try:
            plan = quantize_plan(w, z, sf, sw)
            run = SimulatedInt32Controller(
                plan.w_mean_q, plan.w_var_q, plan.bias_q
            ).score(plan.z_mean_q, plan.z_var_q)
        except Int32OverflowError:
            continue
        g = guarantee_for_values(w, z, plan, run)
        prop_checked += 1
        L = w["w_mean"] * z[0] + w["w_var"] * z[1] + w["bias"]
        Q = plan.output_scale
        bound = g.bound_integer_units + g.guard_integer_units
        empirical_err = abs(run.score - Q * L)
        if empirical_err > bound + 1e-7 * max(1.0, abs(run.score), abs(Q * L)):
            prop_violations.append(("bound", w, z, sf, sw, run.score, Q * L, empirical_err, bound))
        if g.guaranteed_same_verdict:
            prop_guaranteed += 1
            int_sign = 1 if run.score >= 0 else -1
            float_sign = 1 if L >= 0 else -1
            if int_sign != float_sign or abs(run.score) <= bound:
                prop_violations.append(("guarantee", w, z, sf, sw, run.score, L, bound))
    check(f"性质测试 {prop_checked} 组随机定点（其中 {prop_guaranteed} 组保证采用）"
          f"：误差界成立且保证组判级全同号",
          not prop_violations and prop_guaranteed > 100,
          f"violations={prop_violations[:2]}")

    # 5.7 自动选尺度对内置坏图全部可读照片 × 4 个已提交步均选出 i32 安全方案，
    #     且直接采用的结论与浮点模型一致（用 demo 会话历史权重）
    tri_unit = run_inspection_triage_demo(_DATA_DIR)
    tu_sid = tri_unit["session_id"]
    tu_session = None
    from app.engine import get_session as _get_session
    tu_session = _get_session(tu_sid)
    sample_paths = [s.path for s in tu_session.sample_log]
    auto_ok = 0
    auto_agree = 0
    for sp in sample_paths:
        feat = read_gray_features(sp)
        zz = transform_features(feat.gray_mean, feat.gray_variance)
        for step in range(1, tu_session.step + 1):
            ww = tu_session.history[step - 1].weights_after
            search = select_safe_plan(ww, [float(zz[0]), float(zz[1])])
            gg = guarantee_for_values(ww, [float(zz[0]), float(zz[1])], search.plan, search.run)
            auto_ok += 1
            if gg.guaranteed_same_verdict:
                L = ww["w_mean"] * zz[0] + ww["w_var"] * zz[1] + ww["bias"]
                if (search.run.verdict_code == 1) == (L >= 0):
                    auto_agree += 1
    check(f"自动选尺度对 {len(sample_paths)} 张可读样本×{tu_session.step} 步"
          f"={auto_ok} 组全部 i32 安全，保证组整数/浮点判级一致 {auto_agree} 组",
          auto_ok == len(sample_paths) * tu_session.step and auto_agree > 0,
          f"auto_ok={auto_ok} agree={auto_agree}")

    # 5.8 服务层直接调用：未提交步号抛 StepNotCommitted；读图失败返回结构化转人工
    try:
        run_inspection(tu_session, step=tu_session.step + 1, path=direct_path)
        check("run_inspection 请求超范围步号 -> StepNotCommitted", False, "未抛异常")
    except StepNotCommitted as exc:
        check("run_inspection 超范围步号抛 StepNotCommitted(committed_steps)",
              exc.committed_steps == tu_session.step, str(exc))
    fail_res = run_inspection(tu_session, step=1,
                              path=str(Path(_DATA_DIR) / "no_such_photo_xyz.png"))
    check("run_inspection 缺失图片 -> disposition=manual_review/image_unreadable",
          fail_res["disposition"] == "manual_review"
          and fail_res["reason_code"] == "image_unreadable"
          and "文件不存在" in fail_res["reason"], str(fail_res.get("reason")))

    return _summary(passed, failures)


def _summary(passed: int, failures: list[tuple[str, str]]) -> int:
    print("\n" + "=" * 72)
    if failures:
        print(f"自测未通过：{passed} passed, {len(failures)} failed")
        for name, detail in failures:
            print(f"  - {name} :: {detail}")
        return 1
    print(f"自测全部通过：{passed} 项检查 OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
