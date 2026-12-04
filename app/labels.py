"""标签归一化。

内部统一用整数：
    0 = 完好（intact / ok）
    1 = 破损（broken / defect）

API 清单里允许的写法（大小写、中英文、数字均可）：
    完好: "intact", "ok", "good", "完好", "正常", "0", 0, False
    破损: "broken", "defect", "damaged", "破损", "缺陷", "裂", "1", 1, True
"""

from __future__ import annotations

from typing import Any

INTACT = 0
BROKEN = 1

_LABEL_MAP: dict[str, int] = {
    # 完好
    "intact": INTACT,
    "ok": INTACT,
    "okay": INTACT,
    "good": INTACT,
    "fine": INTACT,
    "normal": INTACT,
    "pass": INTACT,
    "0": INTACT,
    "false": INTACT,
    "no": INTACT,
    "完好": INTACT,
    "正常": INTACT,
    "合格": INTACT,
    "良好": INTACT,
    # 破损
    "broken": BROKEN,
    "break": BROKEN,
    "defect": BROKEN,
    "defective": BROKEN,
    "damaged": BROKEN,
    "damage": BROKEN,
    "cracked": BROKEN,
    "crack": BROKEN,
    "fail": BROKEN,
    "ng": BROKEN,
    "1": BROKEN,
    "true": BROKEN,
    "yes": BROKEN,
    "破损": BROKEN,
    "缺陷": BROKEN,
    "损坏": BROKEN,
    "破裂": BROKEN,
    "裂纹": BROKEN,
    "开裂": BROKEN,
    "不合格": BROKEN,
}


def normalize_label(value: Any) -> int:
    """把清单中的标签写法归一为 0/1；无法识别时抛出 ValueError。"""
    if isinstance(value, bool):
        return BROKEN if value else INTACT
    if isinstance(value, int):
        if value in (INTACT, BROKEN):
            return value
        raise ValueError(f"不支持的数字标签: {value!r}（只允许 0=完好, 1=破损）")
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _LABEL_MAP:
            return _LABEL_MAP[key]
        # 允许中文标签前后带空白或标点
        for alias, code in _LABEL_MAP.items():
            if alias and alias in value:
                return code
    raise ValueError(f"无法识别的标签: {value!r}（允许 intact/broken、完好/破损、0/1）")


def label_name(code: int) -> str:
    return "broken" if code == BROKEN else "intact"


def label_name_zh(code: int) -> str:
    return "破损" if code == BROKEN else "完好"
