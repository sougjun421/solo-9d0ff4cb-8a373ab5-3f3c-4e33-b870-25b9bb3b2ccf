"""内置确定性 PNG 样例与两份场景清单。

所有图片由代码在本地生成（固定种子，可复现），不依赖任何下载：

- ``bad_images``：两个工位各 16 条有序条目、批次上限 4（4 步）。
  其中混有“非 PNG 字节 / 空文件 / 被截断的 PNG”三类读不出的图，
  且第 4 个窗口两边全部是坏图（用于覆盖“两批都无有效样本，只推进位置”）。
- ``interrupt_retry``：两个工位各 12 条可读 PNG、批次上限 4（3 步），
  配合在第 2 次步尝试对工位 B 注入一次性中断，演示回滚与原步重试。

生成的文件位于 ``<DATA_DIR>/samples/<scenario>/station_{a,b}/``。
"""

from __future__ import annotations

import io
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

# 条目计划：(文件名, 图像类型, 标签)
# 图像类型：intact 完好合成图 / broken 带裂纹破损合成图 /
#           notpng 伪 PNG 字节 / empty 空文件 / trunc 截断 PNG
PlanItem = Tuple[str, str, str]

BAD_IMAGES_PLAN: Dict[str, List[PlanItem]] = {
    "station_a": [
        # 第 1 步窗口 [0:4]：4 张全部可读
        ("a_intact_01.png", "intact", "intact"),
        ("a_intact_02.png", "intact", "intact"),
        ("a_broken_01.png", "broken", "broken"),
        ("a_intact_03.png", "intact", "intact"),
        # 第 2 步窗口 [4:8]：2 张破损可读 + 2 张坏图
        ("a_broken_02.png", "broken", "broken"),
        ("a_unread_notpng_01.png", "notpng", "broken"),
        ("a_broken_03.png", "broken", "broken"),
        ("a_unread_trunc_01.png", "trunc", "intact"),
        # 第 3 步窗口 [8:12]：4 张全部读不出 -> 该步无有效样本
        ("a_unread_notpng_02.png", "notpng", "broken"),
        ("a_unread_trunc_02.png", "trunc", "intact"),
        ("a_unread_empty_01.png", "empty", "broken"),
        ("a_unread_notpng_03.png", "notpng", "intact"),
        # 第 4 步窗口 [12:16]：4 张全部可读
        ("a_intact_04.png", "intact", "intact"),
        ("a_broken_04.png", "broken", "broken"),
        ("a_intact_05.png", "intact", "intact"),
        ("a_broken_05.png", "broken", "broken"),
    ],
    "station_b": [
        # 第 1 步窗口 [0:4]
        ("b_intact_01.png", "intact", "intact"),
        ("b_broken_01.png", "broken", "broken"),
        ("b_intact_02.png", "intact", "intact"),
        ("b_intact_03.png", "intact", "intact"),
        # 第 2 步窗口 [4:8]
        ("b_broken_02.png", "broken", "broken"),
        ("b_unread_notpng_01.png", "notpng", "intact"),
        ("b_unread_trunc_01.png", "trunc", "broken"),
        ("b_broken_03.png", "broken", "broken"),
        # 第 3 步窗口 [8:12]：全部坏图
        ("b_unread_trunc_02.png", "trunc", "intact"),
        ("b_unread_notpng_02.png", "notpng", "broken"),
        ("b_unread_empty_01.png", "empty", "intact"),
        ("b_unread_trunc_03.png", "trunc", "broken"),
        # 第 4 步窗口 [12:16]
        ("b_broken_04.png", "broken", "broken"),
        ("b_intact_04.png", "intact", "intact"),
        ("b_broken_05.png", "broken", "broken"),
        ("b_intact_05.png", "intact", "intact"),
    ],
}

INTERRUPT_RETRY_PLAN: Dict[str, List[PlanItem]] = {
    "station_a": [
        ("ir_a_intact_01.png", "intact", "intact"),
        ("ir_a_broken_01.png", "broken", "broken"),
        ("ir_a_intact_02.png", "intact", "intact"),
        ("ir_a_broken_02.png", "broken", "broken"),
        # 第 2 步窗口：中断样例中该步在工位 B 被注入中断
        ("ir_a_intact_03.png", "intact", "intact"),
        ("ir_a_broken_03.png", "broken", "broken"),
        ("ir_a_intact_04.png", "intact", "intact"),
        ("ir_a_broken_04.png", "broken", "broken"),
        # 第 3 步窗口
        ("ir_a_broken_05.png", "broken", "broken"),
        ("ir_a_intact_05.png", "intact", "intact"),
        ("ir_a_broken_06.png", "broken", "broken"),
        ("ir_a_intact_06.png", "intact", "intact"),
    ],
    "station_b": [
        ("ir_b_intact_01.png", "intact", "intact"),
        ("ir_b_broken_01.png", "broken", "broken"),
        ("ir_b_intact_02.png", "intact", "intact"),
        ("ir_b_broken_02.png", "broken", "broken"),
        # 第 2 步窗口：故障在读取该窗口时触发
        ("ir_b_intact_03.png", "intact", "intact"),
        ("ir_b_broken_03.png", "broken", "broken"),
        ("ir_b_intact_04.png", "intact", "intact"),
        ("ir_b_broken_04.png", "broken", "broken"),
        # 第 3 步窗口
        ("ir_b_broken_05.png", "broken", "broken"),
        ("ir_b_intact_05.png", "intact", "intact"),
        ("ir_b_broken_06.png", "broken", "broken"),
        ("ir_b_intact_06.png", "intact", "intact"),
    ],
}

SCENARIO_PLANS: Dict[str, Dict[str, List[PlanItem]]] = {
    "bad_images": BAD_IMAGES_PLAN,
    "interrupt_retry": INTERRUPT_RETRY_PLAN,
}

SCENARIO_META: Dict[str, Dict[str, str]] = {
    "bad_images": {
        "key": "bad_images",
        "title": "内置样例：坏图文件名回传 + 其余照片继续训练",
        "description": (
            "两个工位各 16 条有序 PNG（含非 PNG、空文件、截断 PNG），batch_cap=4 共 4 步；"
            "第 3 步两边均无有效样本，只推进取样位置。返回所有读不出的文件名与每步有效样本数、权重。"
        ),
        "endpoint": "POST /demo/bad-images",
    },
    "interrupt_retry": {
        "key": "interrupt_retry",
        "title": "内置样例：工位中断 → 状态回滚 → 重试原步成功",
        "description": (
            "两个工位各 12 张可读 PNG，batch_cap=4 共 3 步；第 2 次步尝试时工位 B 被注入一次性中断，"
            "权重与两边取样位置停在步前；随后重试同一原步并跑完全部步骤。"
        ),
        "endpoint": "POST /demo/interrupt-retry",
    },
}


def _seed_for(*parts: str) -> int:
    return zlib.crc32("/".join(parts).encode("utf-8")) & 0x7FFFFFFF


def _synthetic_array(seed: int, broken: bool, size: int = 64) -> np.ndarray:
    """生成灰度底图：完好=高亮低噪声；破损=稍暗底图 + 深色裂纹。"""
    rng = np.random.default_rng(seed)
    import random

    py_rng = random.Random(seed)
    if broken:
        base = py_rng.randint(202, 226)
        noise_sd = py_rng.uniform(2.5, 5.0)
    else:
        base = py_rng.randint(216, 240)
        noise_sd = py_rng.uniform(1.2, 3.5)

    arr = np.full((size, size), float(base), dtype=np.float64)
    arr += rng.normal(0.0, noise_sd, size=(size, size))

    if broken:
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        draw = ImageDraw.Draw(img)
        # 1~2 条深色裂纹折线
        for _ in range(py_rng.randint(1, 2)):
            x = py_rng.randint(6, size - 6)
            y = py_rng.randint(2, 14)
            points = [(x, y)]
            for _ in range(py_rng.randint(4, 7)):
                x += py_rng.randint(-7, 7)
                y += py_rng.randint(6, 11)
                x = max(2, min(size - 3, x))
                y = max(2, min(size - 3, y))
                points.append((x, y))
            dark = py_rng.randint(18, 70)
            draw.line(points, fill=dark, width=py_rng.choice([1, 2]))
            # 裂纹端点附近的小块缺损
            ex, ey = points[-1]
            draw.ellipse(
                [ex - 2, ey - 2, ex + py_rng.choice([2, 4]), ey + py_rng.choice([2, 4])],
                fill=max(0, dark - 10),
            )
        return np.asarray(img, dtype=np.uint8)

    # 完好图：加一圈很淡的封口边框纹理，保持低方差
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(img)
    frame = max(0, base - py_rng.randint(8, 16))
    draw.rectangle([3, 3, size - 4, size - 4], outline=frame, width=1)
    return np.asarray(img, dtype=np.uint8)


def _write_readable_png(path: Path, seed: int, broken: bool) -> None:
    arr = _synthetic_array(seed, broken=broken)
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _write_not_png(path: Path, seed: int) -> None:
    # 明确不含 PNG 签名的字节，扩展名仍是 .png
    payload = f"SEAL-QC-FAKE-PNG seed={seed}\n".encode("utf-8")
    payload += bytes((seed * (i + 1) * 37) & 0xFF for i in range(128))
    path.write_bytes(payload)


def _write_empty(path: Path) -> None:
    path.write_bytes(b"")


def _write_truncated_png(path: Path, seed: int) -> None:
    # 用一张高噪声大图产生较长 IDAT，再截断到约 40%，保证解码时报告截断
    arr = _synthetic_array(seed, broken=True, size=128)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG", compress_level=6)
    data = buf.getvalue()
    path.write_bytes(data[: max(64, int(len(data) * 0.4))])


def materialize_item(kind: str, path: Path, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "intact":
        _write_readable_png(path, seed, broken=False)
    elif kind == "broken":
        _write_readable_png(path, seed, broken=True)
    elif kind == "notpng":
        _write_not_png(path, seed)
    elif kind == "empty":
        _write_empty(path)
    elif kind == "trunc":
        _write_truncated_png(path, seed)
    else:  # pragma: no cover - 防御
        raise ValueError(f"未知样例类型: {kind}")


def ensure_scenario(data_dir: str | Path, scenario_key: str) -> dict:
    """确保某个场景的 PNG 已落盘，返回可直接用于 SessionCreate 的清单字典。"""
    if scenario_key not in SCENARIO_PLANS:
        raise KeyError(f"未知内置场景: {scenario_key}")
    data_root = Path(data_dir)
    root = data_root / "samples" / scenario_key
    manifests: List[Dict] = []
    file_count = 0

    for station_key in ("station_a", "station_b"):
        station_dir = root / station_key
        station_dir.mkdir(parents=True, exist_ok=True)
        entries: List[Dict] = []
        for filename, kind, label in SCENARIO_PLANS[scenario_key][station_key]:
            path = station_dir / filename
            seed = _seed_for(scenario_key, station_key, filename)
            # 幂等：文件已存在就保留（生成内容本身由固定种子决定，可复现）
            if not path.exists():
                materialize_item(kind, path, seed)
            if path.exists():
                file_count += 1
            entries.append({"path": str(path.resolve()), "label": label})
        manifests.append({"name": f"{scenario_key}-{station_key}", "entries": entries})

    return {"key": scenario_key, "root": str(root.resolve()), "manifests": manifests,
            "file_count": file_count}


def ensure_all_scenarios(data_dir: str | Path) -> List[Dict]:
    """生成全部内置场景，返回摘要列表（供 prepare_samples 脚本使用）。"""
    summaries = []
    for key in SCENARIO_PLANS:
        spec = ensure_scenario(data_dir, key)
        summaries.append(
            {
                "key": key,
                "root": spec["root"],
                "manifests": len(spec["manifests"]),
                "entries": sum(len(m["entries"]) for m in spec["manifests"]),
                "files": spec["file_count"],
            }
        )
    return summaries


def list_scenario_meta() -> List[Dict[str, str]]:
    return [SCENARIO_META[key] for key in ("bad_images", "interrupt_retry")]
