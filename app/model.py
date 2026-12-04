"""二分类逻辑回归（特征：灰度均值、灰度方差；参数：w_mean, w_var, bias）。

特征做固定尺度变换，使两个量纲差异很大的统计量落在相近区间，便于演示
在很少的同步步内收敛。变换常数是本教学服务的固定约定，不随会话变化，
因此两个工位、每一步使用的都是同一套特征空间与同一份权重。

    z_mean = (gray_mean - 128) / 64      # 灰度均值 0..255 -> 约 -2..2
    z_var  = gray_variance / 512          # 方差：完好图通常 <30，裂纹破损图 >300
    logit  = w_mean * z_mean + w_var * z_var + bias
    p_broken = sigmoid(logit)             # P(破损=1)
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

WEIGHT_KEYS = ("w_mean", "w_var", "bias")

MEAN_CENTER = 128.0
MEAN_SCALE = 64.0
VAR_SCALE = 512.0

# 权重向量顺序固定为 [w_mean, w_var, bias]
INITIAL_WEIGHTS = np.zeros(3, dtype=np.float64)


def transform_features(gray_mean: float, gray_variance: float) -> np.ndarray:
    """把原始灰度统计量变换为模型输入向量（长度 2）。"""
    return np.array(
        [
            (float(gray_mean) - MEAN_CENTER) / MEAN_SCALE,
            float(gray_variance) / VAR_SCALE,
        ],
        dtype=np.float64,
    )


def sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    """数值稳定的 sigmoid。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[neg])
    out[neg] = exp_z / (1.0 + exp_z)
    return out


def design_matrix(x: np.ndarray) -> np.ndarray:
    """x: (n,2) -> 带偏置列的设计矩阵 (n,3)，列顺序 [z_mean, z_var, 1]。"""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    return np.column_stack([x, np.ones(x.shape[0], dtype=np.float64)])


def predict_proba(weights: np.ndarray, x: np.ndarray) -> np.ndarray:
    """给定权重与特征矩阵，返回 P(破损=1)。"""
    return sigmoid(design_matrix(x) @ np.asarray(weights, dtype=np.float64))


def gradient_sum(weights: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """返回本批样本的梯度**求和**向量（未除以样本数）。

    协调器把两个工位的梯度和相加后，再除以两批有效样本总数，
    即“梯度按有效样本总数求平均”。
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1, 2)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    p = predict_proba(weights, x)
    error = p - y
    return design_matrix(x).T @ error


def bce_loss(weights: np.ndarray, x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    """平均二元交叉熵（仅用于步报告中的 loss_before 观测）。"""
    p = np.clip(predict_proba(weights, x), eps, 1.0 - eps)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def weights_to_dict(weights: np.ndarray | Iterable[float]) -> dict[str, float]:
    w = np.asarray(weights, dtype=np.float64).reshape(3)
    return {key: float(val) for key, val in zip(WEIGHT_KEYS, w)}


def weights_from_dict(data: dict[str, float]) -> np.ndarray:
    return np.array([float(data[key]) for key in WEIGHT_KEYS], dtype=np.float64)
