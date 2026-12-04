"""内置场景编排：供 /docs 一键试跑与 scripts/self_test.py 复用。

两个函数都直接驱动引擎（与 HTTP 路由走同一套 execute_step 代码路径），
返回纯 JSON 可序列化的报告，包含：
- 坏图场景：所有读不出的文件名/原因、各步有效样本数、权重变化、最终回代准确率；
- 中断重试场景：失败尝试的错误、回滚前后核心状态比对、重试原步的窗口一致性。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config
from .engine import (
    Session,
    StationInterrupted,
    create_session,
    evaluate_session,
    execute_step,
)
from .samples import ensure_scenario, list_scenario_meta


def _step_brief(record_dict: Dict[str, Any]) -> Dict[str, Any]:
    """从 StepRecord.to_dict() 中抽取试跑者最关心的字段。"""
    return {
        "step": record_dict["step"],
        "batch_cap": record_dict["batch_cap"],
        "weights_before": record_dict["weights_before"],
        "weights_after": record_dict["weights_after"],
        "gradient_averaged_by_total_valid": record_dict[
            "gradient_averaged_by_total_valid"
        ],
        "loss_before": record_dict["loss_before"],
        "total_valid": record_dict["total_valid"],
        "total_unreadable": record_dict["total_unreadable"],
        "skipped_update": record_dict["skipped_update"],
        "station_valid_counts": [
            {
                "station": s["station"],
                "name": s["name"],
                "cursor_before": s["cursor_before"],
                "cursor_after": s["cursor_after"],
                "scanned_entries": s["scanned_entries"],
                "valid_samples": s["valid_samples"],
                "unreadable_count": s["unreadable_count"],
            }
            for s in record_dict["stations"]
        ],
        "unreadable_files": [
            {
                "station": u["station"],
                "path": u["path"],
                "filename": u["filename"],
                "reason": u["reason"],
            }
            for s in record_dict["stations"]
            for u in s["unreadable"]
        ],
    }


def _core(snapshot: Dict[str, Any]) -> Dict[str, Any]:
    """只保留可回滚核对的核心状态。"""
    return {
        "step": snapshot["step"],
        "weights": snapshot["weights"],
        "cursors": [c["position"] for c in snapshot["cursors"]],
    }


def run_bad_images_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置坏图样例：跑完整 4 步并汇总坏文件名、各步有效数与权重。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "bad_images")

    from .schemas import SessionCreate

    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        name="内置样例-坏图处理",
    )
    session: Session = create_session(req)

    steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        record = execute_step(session)
        steps.append(_step_brief(record.to_dict()))

    state = session.to_dict()
    return {
        "scenario": "bad_images",
        "title": "内置样例：读不出的图返回文件名，其余照片继续训练",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "steps": steps,
        "per_step_valid_counts": [
            {"step": s["step"], "total_valid": s["total_valid"],
             "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
             "total_unreadable": s["total_unreadable"],
             "skipped_update": s["skipped_update"]}
            for s in steps
        ],
        "unreadable": state["unreadable"],
        "unreadable_filenames": [u["filename"] for u in state["unreadable"]],
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "status": state["status"],
        "evaluation": evaluate_session(session),
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": len(session.sample_log),
            "total_unreadable_images": len(session.unreadable_log),
            "zero_valid_steps": [s["step"] for s in steps if s["skipped_update"]],
        },
        "next_actions": [
            "打开 GET /sessions/{id} 查看完整步历史与每张有效图的均值/方差",
            "调用 POST /demo/interrupt-retry 查看中断回滚与重试",
        ],
    }


def run_interrupt_retry_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """内置中断样例：第 2 步首次尝试被工位 B 中断 → 核对回滚 → 重试成功 → 跑完。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "interrupt_retry")

    from .schemas import FaultIn, SessionCreate

    fault = FaultIn(
        station=1,
        at_attempt=2,
        reason="内置样例：工位 B 在第 2 步批次处理中模拟中断（一次性）",
        fire_once=True,
    )
    req = SessionCreate(
        manifests=spec["manifests"],
        batch_cap=config.DEMO_BATCH_CAP,
        learning_rate=config.DEMO_LEARNING_RATE,
        fault=fault,
        name="内置样例-工位中断重试",
    )
    session = create_session(req)

    timeline: List[Dict[str, Any]] = []

    # 第 1 步：正常提交
    step1 = execute_step(session)
    step1_dict = step1.to_dict()
    timeline.append({"phase": "step_1_committed", "step": _step_brief(step1_dict)})
    core_after_step1 = _core(session.core_state())

    # 第 2 步第一次尝试：预期被工位 B 中断
    core_before_fail_attempt = _core(session.core_state())
    failure: Dict[str, Any]
    try:
        execute_step(session)
        # 理论上不会到达
        failure = {"unexpected": "第 2 步首次尝试未触发中断"}
        fail_raised = False
    except StationInterrupted as exc:
        fail_raised = True
        failure = {
            "error": "station_interrupted",
            "message": str(exc),
            "station": exc.station,
            "attempt_step": exc.attempt,
            "reason": exc.reason,
            "processed_before_interrupt": exc.processed,
            "http_hint": "HTTP 接口下此尝试返回 409 Conflict，响应体含 state_before_step",
        }
    core_after_failure = _core(session.core_state())

    rollback_weights = core_before_fail_attempt["weights"] == core_after_failure["weights"]
    rollback_cursors = core_before_fail_attempt["cursors"] == core_after_failure["cursors"]
    rollback_step = core_before_fail_attempt["step"] == core_after_failure["step"] == 1

    # 重试原步（同一个 attempt=2，同样的窗口起点 [4:8]）
    retry_record = execute_step(session)
    retry_dict = retry_record.to_dict()
    retry_core_before = {
        "step": retry_dict["step"] - 1,
        "weights": retry_dict["weights_before"],
        "cursors": [s["cursor_before"] for s in retry_dict["stations"]],
    }
    retry_same_window = (
        retry_core_before["weights"] == core_after_failure["weights"]
        and retry_core_before["cursors"] == core_after_failure["cursors"]
        and retry_dict["step"] == 2
    )
    timeline.append({"phase": "step_2_first_attempt_interrupted", "failure": failure,
                      "core_state_after_failure": core_after_failure})
    timeline.append({"phase": "step_2_retry_committed", "step": _step_brief(retry_dict),
                     "retry_core_before": retry_core_before})

    # 跑完剩余步（第 3 步）
    remaining_steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        rec = execute_step(session)
        remaining_steps.append(_step_brief(rec.to_dict()))
        timeline.append({"phase": f"step_{rec.step}_committed", "step": remaining_steps[-1]})

    state = session.to_dict()
    verification = {
        "interrupt_was_raised": fail_raised,
        "interrupted_station": 1,
        "interrupted_attempt_step": 2,
        "weights_unchanged_after_interrupt": rollback_weights,
        "cursors_unchanged_after_interrupt": rollback_cursors,
        "step_count_unchanged_after_interrupt": rollback_step,
        "retry_used_same_pre_step_weights_and_windows": retry_same_window,
        "retry_committed_step": retry_record.step,
        "final_status_completed": state["status"] == "completed",
        "final_committed_steps": state["step"],
    }

    return {
        "scenario": "interrupt_retry",
        "title": "内置样例：工位中断后权重与取样位置停在步前，重试原步成功",
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "session_id": session.id,
        "config": {"batch_cap": session.batch_cap, "learning_rate": session.learning_rate},
        "manifests": [
            {"name": m["name"], "entry_count": len(m["entries"])} for m in session.manifests
        ],
        "timeline": timeline,
        "remaining_steps": remaining_steps,
        "verification": verification,
        "final_weights": state["weights"],
        "final_cursors": state["cursors"],
        "per_step_valid_counts": [
            {
                "step": s["step"],
                "total_valid": s["total_valid"],
                "station_valid": [c["valid_samples"] for c in s["station_valid_counts"]],
            }
            for s in (
                [_step_brief(step1_dict)]
                + [_step_brief(retry_dict)]
                + remaining_steps
            )
        ],
        "evaluation": evaluate_session(session),
        "summary": {
            "committed_steps": session.step,
            "total_valid_samples": len(session.sample_log),
            "total_unreadable_images": len(session.unreadable_log),
        },
        "next_actions": [
            "在 /docs 对任意会话调用 POST /sessions/{id}/faults 手工注入中断",
            "调用 POST /sessions/{id}/steps 观察 409 回滚响应，再调用一次完成重试",
        ],
    }


def scenarios_catalog() -> List[Dict[str, str]]:
    from .inspection_demo import TRIAGE_META

    return list_scenario_meta() + [dict(TRIAGE_META)]
