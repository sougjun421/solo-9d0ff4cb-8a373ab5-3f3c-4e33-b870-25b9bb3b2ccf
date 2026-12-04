"""`/docs` 一键送检编排：直接判定照片 + 临界转检照片 + 读图失败 + i32 越界。

流程（全部走与 HTTP 路由相同的 :func:`app.inspection.run_inspection` 代码路径）：

1. 复用内置 ``bad_images`` 场景清单创建会话并提交**第 1 步**，拿到 W1；
2. 用 W1 在决策边界附近**确定性合成一张临界 PNG**
   （灰度均值≈128、方差按 ``L=0`` 反解，闭环挑选使生产保证判据失败的像素），
   落盘到 ``<data_dir>/samples/inspection_triage/``（compose 挂载的 ./data 下可见）；
3. 对同一批照片发起送检：
   - 第 1 步权重下的完好/破损照片 → 整数控制器直接判定；
   - 临界照片默认 → 量化保证不足 → 转人工（不计算原模型分数）；
   - 临界照片 ``fallback=recompute`` → 服务端复算原模型；
   - 伪 PNG / 空文件 → 读图失败原因 + 人工去向；
   - 显式超大尺度 → 模拟控制器抓到乘法越界 → 转人工；
4. 继续训练到第 4 步后，用**同一个第 1 步权重**重复送检同一张照片，
   核对定点参数与整数分完全一致（送检选中的权重被固定），
   再用第 4 步权重试送完好/破损照片。

报告中每个 case 都保留完整送检结果（去向、所用路径、定点参数、控制器轨迹、保证核算）。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from . import config
from .engine import create_session, execute_step
from .fixedpoint import guarantee_for_values, select_safe_plan
from .imaging import read_gray_features
from .inspection import (
    REASON_IMAGE_UNREADABLE,
    REASON_NEAR_BOUNDARY,
    REASON_OVERFLOW,
    run_inspection,
)
from .model import VAR_SCALE, transform_features, weights_to_dict
from .samples import ensure_scenario
from .schemas import SessionCreate

TRIAGE_SUBDIR = Path("samples") / "inspection_triage"
CRITICAL_FILENAME = "tri_critical_boundary_step1.png"

TRIAGE_META: Dict[str, str] = {
    "key": "inspection_triage",
    "title": "内置样例：定点整数送检分拣（直接判定 / 临界转检 / 复算 / 读图失败 / i32 越界）",
    "description": (
        "创建 bad_images 训练会话并提交第 1 步；确定性合成一张贴近决策边界的临界 PNG；"
        "逐张调用送检接口，展示整数控制器直接判定、量化保证不足转人工、服务端复算、"
        "坏图读图失败原因、超大尺度乘加越界，以及训练推进后仍固定使用送检步权重。"
    ),
    "endpoint": "POST /demo/inspection-triage",
}


def triage_asset_root(data_dir: str | Path) -> Path:
    root = Path(data_dir) / TRIAGE_SUBDIR
    root.mkdir(parents=True, exist_ok=True)
    return root


def craft_critical_boundary_png(
    path: Path,
    weights_step1: Dict[str, float],
    *,
    size: int = 64,
    seed_count: int = 48,
) -> Dict[str, Any]:
    """合成一张在 W1 下贴近 ``L=0`` 的临界 PNG，并闭环挑选保证失败的候选。

    思路：令 ``z_mean≈0``（灰度均值≈128），由 ``w_var*z_var + bias ≈ 0``
    反解目标方差 ``target_var = -bias/w_var * 512``；然后在固定种子噪声上
    网格搜索噪声强度/均值偏移，用**生产环境同一套**选尺度与保证核算挑选
    ``|score|-(Dmax+guard)`` 最小（最不可能被保证）的像素数组，落盘 PNG。
    """
    wm = float(weights_step1["w_mean"])
    wv = float(weights_step1["w_var"])
    bias = float(weights_step1["bias"])

    target_zm = 0.0
    target_zv = (- (wm * target_zm + bias) / wv) if abs(wv) > 1e-12 else 1.0
    target_var = max(1.0, target_zv * VAR_SCALE)
    target_sd = math.sqrt(target_var)

    best: Optional[Dict[str, Any]] = None
    best_headroom = float("inf")  # 我们要找 headroom = |A|-bound-guard 最小者

    sd_factors = np.linspace(0.94, 1.06, 25)
    shifts = np.linspace(-1.5, 1.5, 13)

    for seed in range(seed_count):
        rng = np.random.default_rng(0x5EA1 + seed * 7919 + 17)  # 确定性种子
        noise = rng.standard_normal((size, size))
        for sd_factor in sd_factors:
            sd = target_sd * float(sd_factor)
            for shift in shifts:
                arr = np.rint(128.0 + float(shift) + sd * noise)
                arr_u = np.clip(arr, 0, 255).astype(np.uint8)
                mean = float(arr_u.mean())
                var = float(arr_u.var())
                z = transform_features(mean, var)
                try:
                    search = select_safe_plan(
                        {"w_mean": wm, "w_var": wv, "bias": bias},
                        [float(z[0]), float(z[1])],
                    )
                    g = guarantee_for_values(
                        {"w_mean": wm, "w_var": wv, "bias": bias},
                        [float(z[0]), float(z[1])],
                        search.plan, search.run,
                    )
                except Exception:
                    continue
                headroom = abs(search.run.score) - (
                    g.bound_integer_units + g.guard_integer_units
                )
                # 优先保证失败（headroom<=0）且最贴近阈值；否则取 headroom 最小
                rank = headroom if headroom <= 0 else headroom + 1e9
                if rank < best_headroom:
                    best_headroom = rank
                    best = {
                        "array": arr_u,
                        "mean": mean,
                        "variance": var,
                        "z_mean": float(z[0]),
                        "z_var": float(z[1]),
                        "score": search.run.score,
                        "guaranteed": g.guaranteed_same_verdict,
                        "headroom": float(headroom),
                        "sf": search.feature_scale,
                        "sw": search.weight_scale,
                    }

    if best is None:  # pragma: no cover - 网格足够密，不会发生
        raise RuntimeError("临界 PNG 合成搜索未找到候选")

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(best["array"], mode="L").save(path, format="PNG")

    # 用与 API 完全相同的读图路径复核落盘结果
    feat = read_gray_features(path)
    z_disk = transform_features(feat.gray_mean, feat.gray_variance)
    return {
        "path": str(path.resolve()),
        "filename": path.name,
        "target": {
            "z_mean": target_zm,
            "z_var_solved": float(target_zv),
            "gray_mean_target": 128.0,
            "gray_variance_target": target_var,
        },
        "crafted_in_memory": {
            "gray_mean": round(best["mean"], 6),
            "gray_variance": round(best["variance"], 6),
            "z_mean": round(best["z_mean"], 6),
            "z_var": round(best["z_var"], 6),
            "auto_controller_score": best["score"],
            "auto_guaranteed": best["guaranteed"],
            "guarantee_headroom_integer_units": round(best["headroom"], 3),
            "selected_scales": {"feature_scale": best["sf"], "weight_scale": best["sw"]},
        },
        "reread_from_disk": {
            "width": feat.width,
            "height": feat.height,
            "gray_mean": round(float(feat.gray_mean), 6),
            "gray_variance": round(float(feat.gray_variance), 6),
            "z_mean": round(float(z_disk[0]), 6),
            "z_var": round(float(z_disk[1]), 6),
        },
    }


def _case(case_id: str, title: str, result: Dict[str, Any], request: Dict[str, Any]) -> Dict[str, Any]:
    return {"case_id": case_id, "title": title, "request": request, "result": result}


def ensure_inspection_triage_asset(data_dir: str | Path) -> Dict[str, Any]:
    """确保 /docs 送检示例用到的临界 PNG 已落盘（供 prepare_samples / 容器入口调用）。

    临界图依赖 bad_images 会话第 1 步的确定性权重 W1：这里在**独立的准备进程**里
    跑一次第 1 步拿到 W1 再合成；与 Web 服务进程的会话注册表互不影响。
    已存在则直接复用（固定种子，内容可复现）。
    """
    data_dir = Path(data_dir)
    critical_path = triage_asset_root(data_dir) / CRITICAL_FILENAME
    if critical_path.exists():
        feat = read_gray_features(critical_path)
        return {
            "path": str(critical_path.resolve()),
            "created": False,
            "gray_mean": round(float(feat.gray_mean), 6),
            "gray_variance": round(float(feat.gray_variance), 6),
        }

    spec = ensure_scenario(data_dir, "bad_images")
    session = create_session(
        SessionCreate(
            manifests=spec["manifests"],
            batch_cap=config.DEMO_BATCH_CAP,
            learning_rate=config.DEMO_LEARNING_RATE,
            name="prepare-inspection-triage-asset",
        )
    )
    step1 = execute_step(session)
    info = craft_critical_boundary_png(critical_path, dict(step1.weights_after))
    return {"path": info["path"], "created": True,
            "crafted": info.get("crafted_in_memory", {})}


def run_inspection_triage_demo(data_dir: Optional[str | Path] = None) -> Dict[str, Any]:
    """跑完整送检分拣编排并返回可直接在 /docs 查看的报告。"""
    data_dir = Path(data_dir or config.DATA_DIR)
    spec = ensure_scenario(data_dir, "bad_images")
    root = Path(spec["root"])
    sta = root / "station_a"
    stb = root / "station_b"
    triage_root = triage_asset_root(data_dir)
    critical_path = triage_root / CRITICAL_FILENAME

    session = create_session(
        SessionCreate(
            manifests=spec["manifests"],
            batch_cap=config.DEMO_BATCH_CAP,
            learning_rate=config.DEMO_LEARNING_RATE,
            name="内置样例-送检定点分拣",
        )
    )

    # —— 训练到第 1 步，得到送检要选用的 W1 ——
    step1 = execute_step(session)
    w1 = dict(step1.weights_after)

    # —— 合成临界照片（幂等：已存在则直接复核元信息）——
    if critical_path.exists():
        feat = read_gray_features(critical_path)
        zc = transform_features(feat.gray_mean, feat.gray_variance)
        critical_fixture = {
            "path": str(critical_path.resolve()),
            "filename": critical_path.name,
            "note": "临界 PNG 已存在（固定种子合成，幂等复用）",
            "reread_from_disk": {
                "width": feat.width, "height": feat.height,
                "gray_mean": round(float(feat.gray_mean), 6),
                "gray_variance": round(float(feat.gray_variance), 6),
                "z_mean": round(float(zc[0]), 6),
                "z_var": round(float(zc[1]), 6),
            },
        }
    else:
        critical_fixture = craft_critical_boundary_png(critical_path, w1)

    cases: List[Dict[str, Any]] = []

    def submit(case_id: str, title: str, *, step: int, path: str,
               fallback: str = "manual",
               feature_scale: Optional[int] = None,
               weight_scale: Optional[int] = None) -> Dict[str, Any]:
        req = {
            "step": step, "path": path, "fallback": fallback,
            "feature_scale": feature_scale, "weight_scale": weight_scale,
        }
        result = run_inspection(
            session,
            step=step, path=path, fallback=fallback,
            feature_scale=feature_scale, weight_scale=weight_scale,
        )
        cases.append(_case(case_id, title, result, req))
        return result

    intact_a1 = str(sta / "a_intact_01.png")
    broken_a1 = str(sta / "a_broken_01.png")
    notpng_a1 = str(sta / "a_unread_notpng_01.png")
    empty_a1 = str(sta / "a_unread_empty_01.png")
    critical = str(critical_path)

    # 1) 第 1 步权重：明确完好 → 整数直接判定
    r_intact_w1 = submit(
        "01_direct_intact_step1", "第1步权重下的明确完好照片 → 整数控制器直接判定",
        step=1, path=intact_a1,
    )
    # 2) 第 1 步权重：明确破损（该步模型尚在早期，真实 logit 余量不大，仍在量化保证内）
    r_broken_w1 = submit(
        "02_direct_broken_step1", "第1步权重下的破损照片 → 整数控制器直接判定",
        step=1, path=broken_a1,
    )
    # 3) 临界照片 + 默认 manual → 保证不足转人工，且不计算原模型分数
    r_crit_manual = submit(
        "03_critical_to_manual", "贴近决策边界的临界照片 → 量化保证不足，转人工",
        step=1, path=critical, fallback="manual",
    )
    # 4) 同一张临界照片 + recompute → 服务端复算原模型
    r_crit_recompute = submit(
        "04_critical_server_recompute", "临界照片 fallback=recompute → 服务端复算",
        step=1, path=critical, fallback="recompute",
    )
    # 5/6) 读图失败：伪 PNG 字节 / 空文件
    r_notpng = submit(
        "05_unreadable_notpng", "伪 PNG 字节（扩展名 .png）→ 读图失败，原因回传并转人工",
        step=1, path=notpng_a1,
    )
    r_empty = submit(
        "06_unreadable_empty", "空文件 → 读图失败，原因回传并转人工",
        step=1, path=empty_a1,
    )
    # 7) 显式超大尺度 → 模拟控制器乘法越界 → 转人工（带逐运算轨迹）
    r_overflow = submit(
        "07_int32_overflow_forced_scales",
        "显式超大尺度（Sf=200000, Sw=20000）→ 乘法结果越 i32，转人工",
        step=1, path=intact_a1, fallback="manual",
        feature_scale=200_000, weight_scale=20_000,
    )

    # —— 训练继续推进到完成（第 2/3/4 步）——
    advance_steps: List[Dict[str, Any]] = []
    while session.status != "completed":
        rec = execute_step(session)
        advance_steps.append({
            "step": rec.step,
            "weights_after": rec.weights_after,
            "total_valid": rec.total_valid,
            "skipped_update": rec.skipped_update,
        })
    w4 = weights_to_dict(session.weights)

    # 8) 训练推进后，用同一个第 1 步权重再次送检同一张完好照片 → 必须与 case 1 完全一致
    r_repin = submit(
        "08_repin_step1_after_training_advanced",
        "训练推进到第4步后，仍指定第1步 → 使用并固定第1步提交权重，参数/分数一致",
        step=1, path=intact_a1,
    )
    # 9/10) 用最终第 4 步权重试送明确照片
    r_intact_w4 = submit(
        "09_direct_intact_step4", "第4步（最终）权重下的完好照片 → 整数直接判定",
        step=4, path=intact_a1,
    )
    r_broken_w4 = submit(
        "10_direct_broken_step4", "第4步（最终）权重下的破损照片 → 整数直接判定",
        step=4, path=broken_a1,
    )

    # —— 固定权重核对 ——
    def int_params(r: Dict[str, Any]) -> Dict[str, Any]:
        fp = r.get("fixed_point") or {}
        return {
            "feature_scale": fp.get("feature_scale_sf"),
            "weight_scale": fp.get("weight_scale_sw"),
            "output_scale": fp.get("output_scale_q"),
            "quant": fp.get("coefficient_quant"),
            "feature_quant": fp.get("feature_quant"),
            "score": (r.get("controller") or {}).get("score"),
            "verdict": (r.get("integer_verdict") or {}).get("verdict"),
        }

    pinning_identical = int_params(r_intact_w1) == int_params(r_repin)
    w1_pinned_matches_history = (
        r_intact_w1["weights_source"]["weights"] == session.history[0].weights_after
        and r_repin["weights_source"]["weights"] == session.history[0].weights_after
    )

    # —— 演示级独立浮点交叉核对（仅编排层核对直接采用的整数结论；API 默认路径未算分）——
    from .model import predict_proba
    crosscheck: List[Dict[str, Any]] = []
    for cid, r in (
        ("01", r_intact_w1), ("02", r_broken_w1),
        ("09", r_intact_w4), ("10", r_broken_w4),
    ):
        img = r["image"]
        z = np.array([img["feature_z_mean"], img["feature_z_var"]], dtype=np.float64)
        w = np.array([
            r["weights_source"]["weights"]["w_mean"],
            r["weights_source"]["weights"]["w_var"],
            r["weights_source"]["weights"]["bias"],
        ], dtype=np.float64)
        x2 = np.array([[z[0], z[1]]], dtype=np.float64)
        p = float(predict_proba(w, x2)[0])
        float_verdict = "broken" if p >= 0.5 else "intact"
        int_verdict = r["integer_verdict"]["verdict"]
        crosscheck.append({
            "case": cid,
            "step": r["requested_step"],
            "filename": img["filename"],
            "float_probability_broken": round(p, 8),
            "float_verdict": float_verdict,
            "integer_verdict": int_verdict,
            "sign_agrees": float_verdict == int_verdict,
        })

    def disp(r: Dict[str, Any]) -> str:
        return r.get("disposition") or "error"

    verification = {
        "direct_intact_step1_integer_adopted": (
            r_intact_w1["disposition"] == "integer_direct"
            and r_intact_w1["integer_verdict"]["verdict"] == "intact"
        ),
        "direct_broken_step1_integer_adopted": (
            r_broken_w1["disposition"] == "integer_direct"
            and r_broken_w1["integer_verdict"]["verdict"] == "broken"
        ),
        "critical_routed_manual_without_float_score": (
            r_crit_manual["disposition"] == "manual_review"
            and r_crit_manual["reason_code"] == REASON_NEAR_BOUNDARY
            and r_crit_manual.get("server_recompute") is None
            and r_crit_manual["guarantee"]["guaranteed_same_verdict_as_float_model"] is False
        ),
        "critical_recompute_returned_original_float_score": (
            r_crit_recompute["disposition"] == "server_recompute"
            and bool(r_crit_recompute["server_recompute"]["computed"])
            and isinstance(r_crit_recompute["server_recompute"]["logit"], float)
        ),
        "unreadable_cases_have_reasons_and_manual_destination": (
            all(
                r["disposition"] == "manual_review"
                and r["reason_code"] == REASON_IMAGE_UNREADABLE
                and bool(r["reason"])
                and r["destination"] == "manual_review_queue"
                for r in (r_notpng, r_empty)
            )
        ),
        "int32_overflow_actually_caught_by_simulated_controller": (
            r_overflow["disposition"] == "manual_review"
            and r_overflow["reason_code"] == REASON_OVERFLOW
            and r_overflow["controller"]["all_multiply_add_results_within_int32"] is False
            and any(
                (op.get("within_int32") is False)
                for op in r_overflow["controller"]["ops"]
            )
        ),
        "step1_weights_pinned_after_training_advanced": (
            pinning_identical and w1_pinned_matches_history and session.step == 4
        ),
        "step4_direct_intact_and_broken": (
            r_intact_w4["disposition"] == "integer_direct"
            and r_intact_w4["integer_verdict"]["verdict"] == "intact"
            and r_broken_w4["disposition"] == "integer_direct"
            and r_broken_w4["integer_verdict"]["verdict"] == "broken"
        ),
        "all_direct_integer_verdicts_agree_with_float_crosscheck": all(
            c["sign_agrees"] for c in crosscheck
        ),
    }

    counts = {"integer_direct": 0, "manual_review": 0, "server_recompute": 0}
    for c in cases:
        counts[disp(c["result"])] = counts.get(disp(c["result"]), 0) + 1

    return {
        "scenario": "inspection_triage",
        "title": TRIAGE_META["title"],
        "data_dir": str(data_dir),
        "sample_root": spec["root"],
        "triage_asset_root": str(triage_root.resolve()),
        "session_id": session.id,
        "session_name": session.name,
        "training": {
            "batch_cap": session.batch_cap,
            "learning_rate": session.learning_rate,
            "committed_steps_after_demo": session.step,
            "step1_weights_pinned": w1,
            "step4_weights_current": w4,
            "advance_steps": advance_steps,
            "note": "送检 case 01-07/08 使用第1步提交后权重；case 09/10 使用第4步权重",
        },
        "critical_fixture": critical_fixture,
        "cases": cases,
        "case_matrix": [
            {
                "case_id": c["case_id"],
                "title": c["title"],
                "request": c["request"],
                "disposition": c["result"].get("disposition"),
                "destination": c["result"].get("destination"),
                "route_path": c["result"].get("route_path"),
                "reason_code": c["result"].get("reason_code"),
                "integer_verdict": (c["result"].get("integer_verdict") or {}).get("verdict"),
                "integer_score": (c["result"].get("controller") or {}).get("score"),
                "guaranteed": (
                    c["result"]["guarantee"]["guaranteed_same_verdict_as_float_model"]
                    if c.get("result", {}).get("guarantee") else None
                ),
                "server_verdict": (
                    c["result"]["server_recompute"]["verdict"]
                    if c.get("result", {}).get("server_recompute") else None
                ),
                "photo_path": c["result"]["image"].get("path"),
                "reason": c["result"].get("reason"),
            }
            for c in cases
        ],
        "pinning_check": {
            "case_01_step1_before_advance": int_params(r_intact_w1),
            "case_08_step1_after_advance": int_params(r_repin),
            "identical_integer_parameters_and_score": pinning_identical,
            "weights_equal_history_step1_weights_after": w1_pinned_matches_history,
            "session_current_weights_after_all_steps": w4,
        },
        "float_crosscheck_for_direct_cases": crosscheck,
        "summary": {
            "total_cases": len(cases),
            **counts,
            "verification_all_true": all(verification.values()),
        },
        "verification": verification,
        "how_to_try": [
            "在 /docs 标签「送检·定点控制器」对任意会话调用 POST /sessions/{session_id}/inspections",
            "请求体 {\"step\": 1, \"path\": \"/data/samples/bad_images/station_a/a_intact_01.png\"} 可直接判定",
            "临界照片路径见 critical_fixture.path（/data/samples/inspection_triage/tri_critical_boundary_step1.png）",
            "命令行演练：DATA_PREFIX=/data bash scripts/curl_inspection.sh",
        ],
    }
