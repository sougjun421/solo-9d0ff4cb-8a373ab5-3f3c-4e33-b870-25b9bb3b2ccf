"""定点化参数生成 + 本地模拟有符号 32 位分拣控制器。

分拣控制器只能用**有符号 32 位整数**打分。本模块把 ``app.model`` 的浮点逻辑回归
``L = w_mean*z_mean + w_var*z_var + bias`` 映射为控制器可执行的整数乘加：

量化约定（系数尺度 ``Sw``、特征尺度 ``Sf`` 均为正整数，输出公共尺度 ``Q = Sf*Sw``）::

    zq_mean = round_half_up(z_mean * Sf)      # 现有特征 z=(mean-128)/64, var/512
    zq_var  = round_half_up(z_var  * Sf)
    wq_mean = round_half_up(w_mean * Sw)
    wq_var  = round_half_up(w_var  * Sw)
    bq      = round_half_up(bias    * Q)      # 偏置直接量化到输出尺度 Q

控制器整数打分（与浮点 logit 相差 Q 倍）::

    A = wq_mean*zq_mean + wq_var*zq_var + bq

判级阈值与原模型一致（``p_broken >= 0.5 <=> L >= 0``）：``A >= 0 -> broken(1)``，
否则 ``intact(0)``。

i32 安全：每一次乘法结果、每一次加法结果都经过 :func:`checked_i32_mul` /
:func:`checked_i32_add` 范围检查（``[-2**31, 2**31-1]``），越界即抛
:class:`Int32OverflowError`，由送检编排把该照片转人工 / 服务端复算。

量化误差保证（默认路径**不计算原模型分数**）：

每个舍入残差 ``alpha = q - x*S`` 满足 ``|alpha| <= 1/2``（整数单位）。令
``W_i = w_i*Sw``、``Z_i = z_i*Sf``，则 ``|A - Q*L| <= Dmax``，其中::

    Dmax = (|W_mean| + |Z_mean| + |W_var| + |Z_var|) / 2 + 1

（两个系数乘积分量各贡献 ``1/4`` 的交叉项合计 ``1/2``，偏置舍入贡献 ``1/2``。）
于是只要 ``|A| > Dmax + guard``，区间 ``Q*L`` 必与 ``A`` 同号，整数判级就**数学上保证**
与原浮点模型同判；否则只能转人工或复算。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# 有符号 32 位整数范围（PLC / 分拣控制器寄存器宽度）
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1

# 自动选尺度时的候选网格（均为正整数；幂次便于控制器移位实现）。
# 搜索时按输出尺度 Q=Sf*Sw 从大到小，取“控制器可安全执行”的最高精度组合。
FEATURE_SCALE_CANDIDATES: Tuple[int, ...] = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096,
)
WEIGHT_SCALE_CANDIDATES: Tuple[int, ...] = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024,
)

# 误差界核算时的保守余量（整数单位）：覆盖 bound 本身的 float64 舍入、
# 原模型 float64 点积的舍入以及量化目标乘积的浮点误差。
GUARD_REL = 1e-9
GUARD_ABS = 1.0


class Int32OverflowError(Exception):
    """某次乘法/加法的结果超出有符号 32 位范围。"""

    def __init__(
        self,
        op: str,
        name: str,
        a: int,
        b: Optional[int],
        attempted_result: int,
        trace: Optional[List[Dict[str, Any]]] = None,
    ):
        self.op = op  # "mul" | "add"
        self.name = name
        self.a = int(a)
        self.b = None if b is None else int(b)
        self.attempted_result = int(attempted_result)
        self.trace: List[Dict[str, Any]] = trace or []
        if op == "mul":
            expr = f"{self.a} * {self.b}"
        else:
            expr = f"{self.a} + {self.b}"
        super().__init__(
            f"控制器 i32 运算越界：{name} {expr} = {self.attempted_result} "
            f"不在 [{INT32_MIN}, {INT32_MAX}] 内"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": "int32_overflow",
            "op": self.op,
            "name": self.name,
            "operands": [self.a, self.b],
            "attempted_result": self.attempted_result,
            "int32_range": [INT32_MIN, INT32_MAX],
            "trace": self.trace,
        }


def round_half_up(value: float, scale: int) -> int:
    """把 ``value * scale`` 四舍五入到最近整数（ ties 向 +∞ 方向取整）。

    对任意实数输入都有 ``|round_half_up(x*S) - x*S| <= 1/2``。
    """
    if scale <= 0:
        raise ValueError("量化尺度必须为正整数")
    return int(math.floor(float(value) * int(scale) + 0.5))


def ensure_int32(value: int, what: str) -> int:
    """断言一个整数落在有符号 32 位范围内，否则抛 :class:`Int32OverflowError`。"""
    value = int(value)
    if value < INT32_MIN or value > INT32_MAX:
        raise Int32OverflowError(
            op="check", name=what, a=value, b=None, attempted_result=value
        )
    return value


def checked_i32_mul(a: int, b: int, name: str, trace: List[Dict[str, Any]]) -> int:
    """模拟控制器的一次 i32 乘法：先按精确整数相乘，再检查结果宽度。"""
    a, b = int(a), int(b)
    result = a * b
    entry = {
        "seq": len(trace) + 1,
        "op": "mul",
        "name": name,
        "a": a,
        "b": b,
        "result": result,
        "within_int32": INT32_MIN <= result <= INT32_MAX,
    }
    if not entry["within_int32"]:
        trace.append(entry)
        raise Int32OverflowError("mul", name, a, b, result, trace=trace)
    trace.append(entry)
    return result


def checked_i32_add(a: int, b: int, name: str, trace: List[Dict[str, Any]]) -> int:
    """模拟控制器的一次 i32 加法：先按精确整数相加，再检查结果宽度。"""
    a, b = int(a), int(b)
    result = a + b
    entry = {
        "seq": len(trace) + 1,
        "op": "add",
        "name": name,
        "a": a,
        "b": b,
        "result": result,
        "within_int32": INT32_MIN <= result <= INT32_MAX,
    }
    if not entry["within_int32"]:
        trace.append(entry)
        raise Int32OverflowError("add", name, a, b, result, trace=trace)
    trace.append(entry)
    return result


@dataclass(frozen=True)
class FixedPointPlan:
    """一组可下发给模拟控制器的定点参数 + 配套尺度。"""

    feature_scale: int
    weight_scale: int
    output_scale: int
    z_mean_q: int
    z_var_q: int
    w_mean_q: int
    w_var_q: int
    bias_q: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "feature_scale_sf": self.feature_scale,
            "weight_scale_sw": self.weight_scale,
            "output_scale_q": self.output_scale,
            "feature_quant": {
                "z_mean_q": self.z_mean_q,
                "z_var_q": self.z_var_q,
            },
            "coefficient_quant": {
                "w_mean_q": self.w_mean_q,
                "w_var_q": self.w_var_q,
                "bias_q": self.bias_q,
            },
            "mapping": {
                "z_mean_q": "round(z_mean * Sf)",
                "z_var_q": "round(z_var * Sf)",
                "w_mean_q": "round(w_mean * Sw)",
                "w_var_q": "round(w_var * Sw)",
                "bias_q": "round(bias * (Sf * Sw))",
                "score": "w_mean_q*z_mean_q + w_var_q*z_var_q + bias_q",
                "logit_reconstructed": "score / Q",
            },
        }


@dataclass
class ControllerRun:
    """本地模拟控制器一次真实打分的结果与逐运算轨迹。"""

    score: int
    verdict_code: int  # 0=完好 intact, 1=破损 broken
    trace: List[Dict[str, Any]] = field(default_factory=list)
    all_ops_within_i32: bool = True

    @property
    def verdict(self) -> str:
        return "broken" if self.verdict_code == 1 else "intact"

    @property
    def verdict_zh(self) -> str:
        return "破损" if self.verdict_code == 1 else "完好"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "controller": "local_simulated_signed_int32_mac",
            "score": self.score,
            "threshold": 0,
            "verdict_code": self.verdict_code,
            "verdict": "broken" if self.verdict_code == 1 else "intact",
            "verdict_zh": "破损" if self.verdict_code == 1 else "完好",
            "all_multiply_add_results_within_int32": self.all_ops_within_i32,
            "ops": self.trace,
        }


class SimulatedInt32Controller:
    """本地模拟的分拣控制器：持有定点系数，对整数量化特征做 i32 乘加。

    这是**真实执行**的整数打分（Python 任意精度先算精确积/和，再逐条核对
    是否落在有符号 32 位范围），不是对浮点结果的近似包装。
    """

    def __init__(self, w_mean_q: int, w_var_q: int, bias_q: int):
        self.w_mean_q = int(w_mean_q)
        self.w_var_q = int(w_var_q)
        self.bias_q = int(bias_q)
        # 系数/偏置寄存器本身也必须可由 i32 承载（偏置已量化到 Q 尺度）
        ensure_int32(self.w_mean_q, "register w_mean_q")
        ensure_int32(self.w_var_q, "register w_var_q")
        ensure_int32(self.bias_q, "register bias_q")

    def score(self, z_mean_q: int, z_var_q: int) -> ControllerRun:
        z_mean_q, z_var_q = int(z_mean_q), int(z_var_q)
        ensure_int32(z_mean_q, "input register z_mean_q")
        ensure_int32(z_var_q, "input register z_var_q")

        trace: List[Dict[str, Any]] = []
        # 两个乘法（每个乘积结果必须在 i32 内）
        p_mean = checked_i32_mul(
            self.w_mean_q, z_mean_q, "w_mean_q * z_mean_q", trace
        )
        p_var = checked_i32_mul(
            self.w_var_q, z_var_q, "w_var_q * z_var_q", trace
        )
        # 两次加法（每次部分和/总和都必须在 i32 内）
        acc = checked_i32_add(p_mean, p_var, "p_mean + p_var", trace)
        score = checked_i32_add(acc, self.bias_q, "acc + bias_q", trace)

        # 阈值 0：与原模型 p_broken>=0.5 <=> logit>=0 完全一致
        verdict_code = 1 if score >= 0 else 0
        return ControllerRun(score=score, verdict_code=verdict_code, trace=trace)


def quantize_plan(
    weights: Mapping[str, float],
    z: Sequence[float],
    feature_scale: int,
    weight_scale: int,
) -> FixedPointPlan:
    """用指定尺度把浮点权重与现有特征量化为定点参数。"""
    sf, sw = int(feature_scale), int(weight_scale)
    if sf <= 0 or sw <= 0:
        raise ValueError("feature_scale 与 weight_scale 必须为正整数")
    q = sf * sw
    z_mean, z_var = float(z[0]), float(z[1])
    w_mean = float(weights["w_mean"])
    w_var = float(weights["w_var"])
    bias = float(weights["bias"])
    return FixedPointPlan(
        feature_scale=sf,
        weight_scale=sw,
        output_scale=q,
        z_mean_q=round_half_up(z_mean, sf),
        z_var_q=round_half_up(z_var, sf),
        w_mean_q=round_half_up(w_mean, sw),
        w_var_q=round_half_up(w_var, sw),
        bias_q=round_half_up(bias, q),
    )


def run_controller_for_plan(plan: FixedPointPlan) -> ControllerRun:
    """用一个定点参数组驱动模拟控制器实际打分。"""
    controller = SimulatedInt32Controller(
        plan.w_mean_q, plan.w_var_q, plan.bias_q
    )
    return controller.score(plan.z_mean_q, plan.z_var_q)


@dataclass
class Guarantee:
    """量化误差保证的核算结果（不依赖原模型分数）。"""

    bound_integer_units: float  # Dmax：|A - Q*L| 的保守上界（控制器整数单位）
    guard_integer_units: float  # 浮点核算余量
    margin_integer_units: int  # |A|：整数分数到判级阈值 0 的距离
    guaranteed_same_verdict: bool
    criterion: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": "rounding_residual_worst_case_bound",
            "bound_dmax_integer_units": round(self.bound_integer_units, 6),
            "guard_integer_units": round(self.guard_integer_units, 6),
            "margin_abs_score_integer_units": self.margin_integer_units,
            "criterion": self.criterion,
            "guaranteed_same_verdict_as_float_model": self.guaranteed_same_verdict,
            "original_float_score_computed": False,
            "note": (
                "判据 |score| > Dmax + guard 成立时，量化后整数判级与原浮点模型"
                "在最坏量化误差下必同判；本过程未计算原模型 logit/概率。"
            ),
        }


def guarantee_for_values(
    weights: Mapping[str, float],
    z: Sequence[float],
    plan: FixedPointPlan,
    run: ControllerRun,
) -> Guarantee:
    """用浮点系数/特征的量级计算最坏量化误差界并给出保证结论。

    这里只做误差量级核算（``|w|``、``|z|``），**不计算** ``w·z+b`` 原模型分数。
    """
    sf, sw = plan.feature_scale, plan.weight_scale
    scaled_sum = (
        abs(float(weights["w_mean"]) * sw)
        + abs(float(z[0]) * sf)
        + abs(float(weights["w_var"]) * sw)
        + abs(float(z[1]) * sf)
    )
    dmax = scaled_sum / 2.0 + 1.0  # 见模块文档推导
    guard = GUARD_ABS + GUARD_REL * max(1.0, scaled_sum + abs(run.score))
    margin = abs(int(run.score))
    guaranteed = margin > dmax + guard
    criterion = (
        f"|score|={margin} > Dmax({dmax:.3f}) + guard({guard:.3f})"
    )
    return Guarantee(
        bound_integer_units=dmax,
        guard_integer_units=guard,
        margin_integer_units=margin,
        guaranteed_same_verdict=bool(guaranteed),
        criterion=criterion,
    )


def build_explicit_plan(
    weights: Mapping[str, float],
    z: Sequence[float],
    feature_scale: int,
    weight_scale: int,
) -> Tuple[FixedPointPlan, ControllerRun]:
    """使用调用方指定的尺度生成参数并立即驱动控制器（越界直接抛出）。"""
    plan = quantize_plan(weights, z, feature_scale, weight_scale)
    run = run_controller_for_plan(plan)
    return plan, run


@dataclass
class ScaleSearchResult:
    plan: FixedPointPlan
    run: ControllerRun
    feature_scale: int
    weight_scale: int
    candidates_tried: int
    overflow_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def to_search_info(self) -> Dict[str, Any]:
        return {
            "strategy": "descending_output_scale_q_then_first_i32_safe",
            "candidate_pairs_tried": self.candidates_tried,
            "selected_feature_scale_sf": self.feature_scale,
            "selected_weight_scale_sw": self.weight_scale,
            "selected_output_scale_q": self.plan.output_scale,
            "overflow_candidates_skipped": len(self.overflow_candidates),
            "overflow_candidates": self.overflow_candidates,
        }


def select_safe_plan(
    weights: Mapping[str, float],
    z: Sequence[float],
    feature_candidates: Sequence[int] = FEATURE_SCALE_CANDIDATES,
    weight_candidates: Sequence[int] = WEIGHT_SCALE_CANDIDATES,
) -> ScaleSearchResult:
    """自动搜索“控制器 i32 安全”的最高精度尺度组合。

    按 ``Q=Sf*Sw`` 降序枚举候选；每组都真实执行一次控制器，记录越界候选。
    返回第一个（最高 Q 的）安全组合；若全部越界则抛出最后一个
    :class:`Int32OverflowError`（带完整搜索记录）。
    """
    pairs = [
        (int(sf), int(sw))
        for sf in feature_candidates
        for sw in weight_candidates
    ]
    pairs.sort(key=lambda p: (p[0] * p[1], min(p[0], p[1])), reverse=True)

    overflow_candidates: List[Dict[str, Any]] = []
    last_overflow: Optional[Int32OverflowError] = None

    for idx, (sf, sw) in enumerate(pairs, start=1):
        plan = quantize_plan(weights, z, sf, sw)
        try:
            run = run_controller_for_plan(plan)
        except Int32OverflowError as exc:
            last_overflow = exc
            overflow_candidates.append(
                {
                    "feature_scale": sf,
                    "weight_scale": sw,
                    "output_scale": sf * sw,
                    "error": exc.to_dict(),
                }
            )
            continue
        return ScaleSearchResult(
            plan=plan,
            run=run,
            feature_scale=sf,
            weight_scale=sw,
            candidates_tried=idx,
            overflow_candidates=overflow_candidates,
        )

    # 所有候选都越界（对本服务训练出的权重与合法 PNG 特征几乎不可能发生）
    assert last_overflow is not None
    last_overflow.search = {  # type: ignore[attr-defined]
        "candidate_pairs": len(pairs),
        "all_overflow": True,
        "overflow_candidates": overflow_candidates,
    }
    raise last_overflow
