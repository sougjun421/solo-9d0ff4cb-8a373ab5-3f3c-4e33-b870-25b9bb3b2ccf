"""送检编排：指定训练会话 + 已提交步号 + 本地 PNG → 定点参数 → 模拟控制器打分。

决策路径（与任务约定逐条对应）：

1. 用会话中**第 ``step`` 步提交后**的权重 ``StepRecord.weights_after`` 生成定点参数；
   该权重是历史记录里的不可变快照，训练继续推进也不会改变本次送检选用的权重。
2. 用现有图像管线（:mod:`app.imaging`）读 PNG、算灰度均值/方差，再用
   :func:`app.model.transform_features` 得到既有特征 z，按配套尺度量化为整数。
3. 本地模拟控制器（:mod:`app.fixedpoint`）用这组输入**真实执行**整数乘加，
   每次乘/加都核对有符号 32 位范围；越界即 ``int32_overflow``，转人工。
4. 计入系数与特征的舍入量化误差（最坏界），只有
   ``|score| > Dmax + guard``（整数判级与原模型必同号）才采用整数结果，
   去向为分拣控制器自动判定（``integer_direct``）。
5. 不满足保证时：默认 ``fallback="manual"`` → 转人工队列并说明原因，
   **不计算原模型分数**；``fallback="recompute"``（或请求 ``recompute=true``）
   才在服务端用选中步的浮点权重复算原模型 logit/概率，去向为服务端复算。
6. PNG 读不出来（不存在/非 PNG/截断/解码失败）→ 结构化返回读图失败原因，
   工件去向为人工队列。
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from .fixedpoint import (
    Guarantee,
    Int32OverflowError,
    FixedPointPlan,
    ControllerRun,
    quantize_plan,
    run_controller_for_plan,
    guarantee_for_values,
    select_safe_plan,
)
from .imaging import UnreadableImageError, read_gray_features
from .model import sigmoid, transform_features

# 工件去向 / 处置枚举
DISPOSITION_INTEGER_DIRECT = "integer_direct"
DISPOSITION_MANUAL_REVIEW = "manual_review"
DISPOSITION_SERVER_RECOMPUTE = "server_recompute"

DESTINATION_CONTROLLER = "sorting_controller_auto"
DESTINATION_MANUAL = "manual_review_queue"
DESTINATION_RECOMPUTE = "server_float_recompute"

ROUTE_INTEGER = "integer_fixed_point_controller"
ROUTE_MANUAL = "manual_queue"
ROUTE_RECOMPUTE = "server_float_model_recompute"

# 转检原因码
REASON_NEAR_BOUNDARY = "quantization_margin_insufficient"
REASON_OVERFLOW = "int32_overflow"
REASON_IMAGE_UNREADABLE = "image_unreadable"
REASON_SCALE_SEARCH_EXHAUSTED = "fixed_point_scale_unavailable"


class StepNotCommitted(ValueError):
    """请求的步号尚未在该会话成功提交。"""

    def __init__(self, session_id: str, step: int, committed_steps: int):
        self.session_id = session_id
        self.step = step
        self.committed_steps = committed_steps
        super().__init__(
            f"会话 {session_id} 只提交了 {committed_steps} 步，"
            f"不能送检第 {step} 步（step 必须是 1..{committed_steps} 的已提交步号）"
        )


def committed_weights(session: Any, step: int) -> Dict[str, float]:
    """取第 step 步**提交后**的权重快照（history[step-1].weights_after）。"""
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise StepNotCommitted(getattr(session, "id", "?"), int(step or 0),
                              getattr(session, "step", 0))
    if step > session.step or step > len(session.history):
        raise StepNotCommitted(session.id, step, session.step)
    record = session.history[step - 1]
    # 历史权重字典是提交时新建的快照，后续训练替换 session.weights 不影响它
    return dict(record.weights_after)


def compute_original_model_score(weights: Dict[str, float], z: List[float]) -> Dict[str, Any]:
    """**唯一**计算原浮点模型分数的地方：服务端复算分支才调用。"""
    logit = float(
        float(weights["w_mean"]) * float(z[0])
        + float(weights["w_var"]) * float(z[1])
        + float(weights["bias"])
    )
    probability = float(sigmoid(logit))
    verdict_code = 1 if probability >= 0.5 else 0
    return {
        "computed": True,
        "model": "logistic_regression_float64",
        "weights_source": "requested_committed_step_weights_after",
        "logit": logit,
        "probability_broken": probability,
        "decision_threshold_probability": 0.5,
        "verdict_code": verdict_code,
        "verdict": "broken" if verdict_code == 1 else "intact",
        "verdict_zh": "破损" if verdict_code == 1 else "完好",
        "rule": "p_broken=sigmoid(w_mean*z_mean+w_var*z_var+bias); p>=0.5 判破损",
    }


def _image_info(feat: Any) -> Dict[str, Any]:
    z = transform_features(feat.gray_mean, feat.gray_variance)
    return {
        "path": feat.path,
        "filename": feat.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
        "width": feat.width,
        "height": feat.height,
        "gray_mean": round(float(feat.gray_mean), 6),
        "gray_variance": round(float(feat.gray_variance), 6),
        "feature_z_mean": round(float(z[0]), 6),
        "feature_z_var": round(float(z[1]), 6),
        "_z": [float(z[0]), float(z[1])],  # 内部传递，序列化前剔除
    }


def _base_response(
    session: Any,
    step: int,
    path: str,
    fallback: str,
    feature_scale: Optional[int],
    weight_scale: Optional[int],
) -> Dict[str, Any]:
    return {
        "inspection_id": "insp_" + uuid.uuid4().hex[:12],
        "created_at": time.time(),
        "session_id": session.id,
        "session_name": session.name,
        "requested_step": step,
        "fallback": fallback,
        "requested_scales": (
            None
            if feature_scale is None or weight_scale is None
            else {"feature_scale": feature_scale, "weight_scale": weight_scale}
        ),
        "weights_source": None,
        "image": {"path": path, "filename": path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1]},
        "fixed_point": None,
        "controller": None,
        "guarantee": None,
        "disposition": None,
        "destination": None,
        "destination_zh": None,
        "route_path": None,
        "reason_code": None,
        "reason": None,
        "integer_verdict": None,
        "server_recompute": None,
        "artifact": None,
    }


def _finalize_artifact(result: Dict[str, Any]) -> Dict[str, Any]:
    result["artifact"] = {
        "photo_path": result["image"].get("path"),
        "filename": result["image"].get("filename"),
        "destination": result["destination"],
        "destination_zh": result["destination_zh"],
        "route_path": result["route_path"],
        "adopted_verdict": (
            result["server_recompute"]["verdict"]
            if result["disposition"] == DISPOSITION_SERVER_RECOMPUTE
            else (result["integer_verdict"]["verdict"]
                  if result["disposition"] == DISPOSITION_INTEGER_DIRECT
                  else None)
        ),
    }
    return result


def _append_log(session: Any, result: Dict[str, Any]) -> None:
    """把送检摘要（完整结果也保留在会话 inspection_log 中）记入会话。"""
    record = {
        "inspection_id": result["inspection_id"],
        "created_at": result["created_at"],
        "step": result["requested_step"],
        "path": result["image"].get("path"),
        "filename": result["image"].get("filename"),
        "disposition": result["disposition"],
        "destination": result["destination"],
        "route_path": result["route_path"],
        "reason_code": result["reason_code"],
        "reason": result["reason"],
        "integer_score": (
            result["controller"].get("score") if result.get("controller") else None
        ),
        "integer_verdict": (
            result["integer_verdict"]["verdict"] if result.get("integer_verdict") else None
        ),
        "server_verdict": (
            result["server_recompute"]["verdict"] if result.get("server_recompute") else None
        ),
        "guaranteed": (
            result["guarantee"]["guaranteed_same_verdict_as_float_model"]
            if result.get("guarantee") else None
        ),
        "full_result": result,
    }
    session.inspection_log.append(record)


def _manual(result: Dict[str, Any], code: str, reason: str,
            overflow: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    result["disposition"] = DISPOSITION_MANUAL_REVIEW
    result["destination"] = DESTINATION_MANUAL
    result["destination_zh"] = "人工复检队列"
    result["route_path"] = ROUTE_MANUAL
    result["reason_code"] = code
    result["reason"] = reason
    if overflow is not None:
        result["int32_overflow"] = overflow
    return _finalize_artifact(result)


def _recompute(
    result: Dict[str, Any],
    weights: Dict[str, float],
    z: List[float],
    trigger_code: str,
    trigger_reason: str,
) -> Dict[str, Any]:
    """复算分支：此刻才计算原模型分数并采用服务端结果。"""
    score = compute_original_model_score(weights, z)
    result["server_recompute"] = {
        **score,
        "trigger_reason_code": trigger_code,
        "trigger_reason": trigger_reason,
    }
    result["disposition"] = DISPOSITION_SERVER_RECOMPUTE
    result["destination"] = DESTINATION_RECOMPUTE
    result["destination_zh"] = "服务端浮点模型复算"
    result["route_path"] = ROUTE_RECOMPUTE
    result["reason_code"] = "fallback_server_recompute"
    result["reason"] = (
        f"整数定点结果未被保证采用（{trigger_code}）；按 fallback=recompute "
        f"由服务端用第 {result['requested_step']} 步提交后权重复算原模型："
        f"{score['verdict_zh']}（logit={score['logit']:+.6f}，"
        f"P(破损)={score['probability_broken']:.6f}）。原模型分数仅在本复算分支计算。"
    )
    return _finalize_artifact(result)


def run_inspection(
    session: Any,
    *,
    step: int,
    path: str,
    fallback: str = "manual",
    feature_scale: Optional[int] = None,
    weight_scale: Optional[int] = None,
) -> Dict[str, Any]:
    """执行一次送检，返回纯 JSON 可序列化结果；同时把记录挂到会话上。

    调用方（HTTP 层）负责把 :class:`StepNotCommitted` / ``SessionNotFound``
    映射为 HTTP 错误；读图失败、i32 越界、保证不足都是**正常业务结果**（200），
    体现在 ``disposition`` 与 ``reason_code`` 中。
    """
    if fallback not in ("manual", "recompute"):
        raise ValueError(f"fallback 只允许 manual/recompute，收到 {fallback!r}")

    with session.lock:
        weights = committed_weights(session, step)  # 可能抛 StepNotCommitted
        result = _base_response(
            session, step, path, fallback, feature_scale, weight_scale
        )
        result["weights_source"] = {
            "session_id": session.id,
            "committed_step": step,
            "weight_stage": "weights_after_commit",
            "weights": {k: float(v) for k, v in weights.items()},
            "note": "固定取用该步提交后的权重快照；后续训练推进不改变本次选用权重",
        }

        # 1) 读图 + 既有特征（失败 → 转人工并说明原因，不触碰模型分数）
        try:
            feat = read_gray_features(path)
        except UnreadableImageError as exc:
            result["image"] = {
                "path": exc.path,
                "filename": exc.path.rsplit("/", 1)[-1].rsplit("\\", 1)[-1],
                "readable": False,
                "error_type": type(exc).__name__,
                "reason": exc.reason,
            }
            reason = (
                f"PNG 读图失败：{exc.reason}（{type(exc).__name__}）；"
                f"路径 {exc.path}。该工件转人工复检，未计算任何模型分数。"
            )
            out = _manual(result, REASON_IMAGE_UNREADABLE, reason)
            _append_log(session, out)
            return out

        info = _image_info(feat)
        z: List[float] = info.pop("_z")
        info["readable"] = True
        result["image"] = info

        # 2) 生成定点参数 + 3) 模拟控制器实际打分（i32 逐条检查）
        search_info: Optional[Dict[str, Any]] = None
        overflow: Optional[Int32OverflowError] = None
        plan: Optional[FixedPointPlan] = None
        run: Optional[ControllerRun] = None
        guarantee: Optional[Guarantee] = None

        explicit = feature_scale is not None and weight_scale is not None
        overflow_detail: Optional[Dict[str, Any]] = None
        try:
            if explicit:
                # 先量化拿到完整参数（即使随后控制器越界也能回传参数与轨迹）
                plan = quantize_plan(weights, z, int(feature_scale), int(weight_scale))
                search_info = {
                    "strategy": "caller_specified_scales",
                    "selected_feature_scale_sf": feature_scale,
                    "selected_weight_scale_sw": weight_scale,
                    "selected_output_scale_q": int(feature_scale) * int(weight_scale),
                }
                run = run_controller_for_plan(plan)
            else:
                search = select_safe_plan(weights, z)
                plan, run = search.plan, search.run
                search_info = search.to_search_info()
            guarantee = guarantee_for_values(weights, z, plan, run)
        except Int32OverflowError as exc:
            overflow = exc
            overflow_detail = exc.to_dict()
            if getattr(exc, "search", None):
                overflow_detail["scale_search"] = exc.search
            if plan is not None:
                result["fixed_point"] = {
                    **plan.to_dict(),
                    "scale_selection": search_info,
                    "controller_execution": "failed_with_int32_overflow",
                }
            else:
                result["fixed_point"] = {
                    "scale_selection": search_info,
                    "requested_scales": (
                        None
                        if feature_scale is None or weight_scale is None
                        else {"feature_scale": feature_scale, "weight_scale": weight_scale}
                    ),
                }
            result["controller"] = {
                "controller": "local_simulated_signed_int32_mac",
                "all_multiply_add_results_within_int32": False,
                "ops": exc.trace,
                "overflow": overflow_detail,
            }
        else:
            result["fixed_point"] = {
                **plan.to_dict(),
                "scale_selection": search_info,
            }
            result["controller"] = run.to_dict()
            result["guarantee"] = guarantee.to_dict()
            result["integer_verdict"] = {
                "code": run.verdict_code,
                "verdict": run.verdict,
                "verdict_zh": run.verdict_zh,
                "score": run.score,
            }

        # 4) 采用决策
        if overflow is None and guarantee is not None and guarantee.guaranteed_same_verdict:
            result["disposition"] = DISPOSITION_INTEGER_DIRECT
            result["destination"] = DESTINATION_CONTROLLER
            result["destination_zh"] = "分拣控制器整数定点自动判定"
            result["route_path"] = ROUTE_INTEGER
            result["reason_code"] = None
            result["reason"] = (
                f"整数控制器打分 A={run.score}（Q={plan.output_scale}，"
                f"重建 logit≈{run.score / plan.output_scale:+.6f}）；"
                f"量化最坏误差界 Dmax+guard={guarantee.bound_integer_units + guarantee.guard_integer_units:.3f} "
                f"< |A|={abs(run.score)}，计入系数与特征量化误差后仍可保证与原模型同判，"
                f"采用整数结果：{run.verdict_zh}（code={run.verdict_code}）。"
            )
            out = _finalize_artifact(result)
            _append_log(session, out)
            return out

        # 整数结果不能被保证（临界分数）或控制器 i32 越界
        if overflow is not None:
            code = REASON_OVERFLOW
            detail = exc_reason(overflow)
            trigger = f"int32_overflow: {detail}"
            manual_reason = (
                f"定点乘加无法在有符号 32 位内完成：{detail}。"
                f"该参数组不能下发给分拣控制器，工件转人工复检；"
                f"可改用更小尺度（省略 scale 由服务端自动选尺度）或让服务端复算。"
            )
        else:
            code = REASON_NEAR_BOUNDARY
            assert guarantee is not None and plan is not None and run is not None
            manual_reason = (
                f"分数贴近判级阈值：整数分 |A|={abs(run.score)} 未超过量化误差保守界 "
                f"Dmax+guard={guarantee.bound_integer_units + guarantee.guard_integer_units:.3f}"
                f"（{guarantee.criterion}）。计入系数/特征量化误差后不能**保证**与原模型同判，"
                f"为避免误分拣，该照片转人工复检（默认不计算原模型分数）；"
                f"也可用 fallback=recompute 让服务端按第 {step} 步权重复算。"
            )
            trigger = REASON_NEAR_BOUNDARY

        if fallback == "recompute":
            out = _recompute(result, weights, z, trigger_code=code, trigger_reason=manual_reason)
        else:
            out = _manual(result, code, manual_reason, overflow=overflow_detail)
        _append_log(session, out)
        return out


def exc_reason(exc: Int32OverflowError) -> str:
    d = exc.to_dict()
    if d["op"] == "check":
        return f"寄存器/操作数 {d['name']}={d['attempted_result']} 超出 i32 范围"
    return (
        f"{d['name']} 操作数 {d['operands'][0]} ×/＋ {d['operands'][1]} "
        f"的结果 {d['attempted_result']} 超出 i32 范围 "
        f"[{d['int32_range'][0]}, {d['int32_range'][1]}]"
    )
