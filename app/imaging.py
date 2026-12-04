"""本地 PNG 读取与灰度特征提取。

任何读不出来的图（文件不存在、不是 PNG、截断、解码失败等）都会抛出
``UnreadableImageError``，由工位捕获并把**文件名/路径**记入本步的
``unreadable`` 列表，同批其余照片继续训练。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

PathLike = Union[str, Path]


class UnreadableImageError(Exception):
    """单张 PNG 无法读取或解码。"""

    def __init__(self, path: str, reason: str):
        self.path = path
        self.reason = reason
        super().__init__(f"无法读取图像 {path}: {reason}")


@dataclass(frozen=True)
class GrayFeatures:
    path: str
    width: int
    height: int
    gray_mean: float
    gray_variance: float  # 像素灰度的总体方差（ddof=0），取值在 0..~65025


def read_gray_features(path: PathLike) -> GrayFeatures:
    """读取一张本地 PNG，转灰度后计算均值与方差。

    灰度转换使用 Pillow 的 ``convert("L")``（ITU-R 601 亮度加权）。
    """
    p = Path(path)
    path_str = str(p)

    if not p.exists():
        raise UnreadableImageError(path_str, "文件不存在")
    if not p.is_file():
        raise UnreadableImageError(path_str, "路径不是普通文件")

    try:
        # 用 with 确保文件句柄关闭；load() 会真正解码，截断 PNG 在这里报错
        with Image.open(p) as im:
            im.load()
            width, height = im.size
            if width <= 0 or height <= 0:
                raise UnreadableImageError(path_str, f"图像尺寸非法: {width}x{height}")
            gray = im.convert("L")
            arr = np.asarray(gray, dtype=np.float64)
    except UnreadableImageError:
        raise
    except Exception as exc:  # 解码层面的一切问题都归为“读不出的图”
        raise UnreadableImageError(
            path_str, f"{type(exc).__name__}: {exc}"
        ) from exc

    return GrayFeatures(
        path=path_str,
        width=int(width),
        height=int(height),
        gray_mean=float(arr.mean()),
        gray_variance=float(arr.var()),
    )
