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
    from app.model import weights_to_dict
    from app.imaging import UnreadableImageError, read_gray_features
    from app.samples import ensure_scenario
    from app.schemas import SessionCreate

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
        check("OpenAPI 包含全部关键路径",
              all(p in paths for p in (
                  "/sessions", "/sessions/{session_id}/steps", "/sessions/{session_id}/run",
                  "/sessions/{session_id}/faults", "/sessions/{session_id}/interrupt",
                  "/demo/bad-images", "/demo/interrupt-retry", "/demo/scenarios", "/meta")),
              str(sorted(paths)))

        r = client.get("/demo/scenarios")
        check("GET /demo/scenarios 返回两个内置场景",
              r.status_code == 200 and len(r.json().get("scenarios", [])) == 2, r.text[:200])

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
