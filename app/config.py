"""运行配置：全部可通过环境变量覆盖（Docker Compose 已注入）。"""

from __future__ import annotations

import os
from pathlib import Path


def _env_str(key: str, default: str) -> str:
    value = os.environ.get(key)
    return value if value not in (None, "") else default


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env_str(key, str(default)))
    except ValueError:
        return default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env_str(key, str(default)))
    except ValueError:
        return default


# 内置样例与运行期生成 PNG 的根目录（容器内为 /data，本地默认为仓库 ./data）
DATA_DIR: Path = Path(_env_str("SEAL_QC_DATA_DIR", str(Path.cwd() / "data")))

HOST: str = _env_str("SEAL_QC_HOST", "0.0.0.0")
PORT: int = _env_int("SEAL_QC_PORT", 8000)

# 每个工位每步默认最多读取的清单条目数（坏图也占一个取样位置）
DEFAULT_BATCH_CAP: int = _env_int("SEAL_QC_BATCH_CAP", 4)
# 默认学习率（特征已做固定尺度变换，1.0 适合内置样例的少量更新步）
DEFAULT_LEARNING_RATE: float = _env_float("SEAL_QC_LR", 1.0)
# run 接口的安全上限，防止清单异常导致死循环
DEFAULT_MAX_STEPS: int = _env_int("SEAL_QC_MAX_STEPS", 1000)

# 内置场景使用的学习率 / 批次上限（保证少量步数内收敛、结果可复现）
DEMO_BATCH_CAP = 4
DEMO_LEARNING_RATE = 1.0
