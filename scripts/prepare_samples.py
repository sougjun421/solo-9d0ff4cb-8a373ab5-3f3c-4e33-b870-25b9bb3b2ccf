#!/usr/bin/env python3
"""生成内置 PNG 样例到指定数据目录（幂等，固定种子可复现）。

用法：
    python scripts/prepare_samples.py                 # 生成到仓库 ./data
    python scripts/prepare_samples.py --data-dir /data
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许从仓库根目录直接运行本脚本
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.samples import ensure_all_scenarios  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="生成封口质检内置 PNG 样例")
    parser.add_argument(
        "--data-dir",
        default=str(Path(__file__).resolve().parent.parent / "data"),
        help="样例根目录（默认仓库 ./data；容器内为 /data）",
    )
    args = parser.parse_args()

    summaries = ensure_all_scenarios(Path(args.data_dir))
    print(f"[prepare_samples] data_dir={args.data_dir}")
    for item in summaries:
        print(
            f"  - {item['key']:<16} root={item['root']} "
            f"manifests={item['manifests']} entries={item['entries']} files={item['files']}"
        )

    # 送检 /docs 示例所需的临界边界 PNG（依赖 bad_images 第 1 步确定性权重）
    try:
        from app.inspection_demo import ensure_inspection_triage_asset

        triage = ensure_inspection_triage_asset(Path(args.data_dir))
        print(
            f"  - inspection_triage  critical={Path(triage['path']).name} "
            f"created={triage['created']} path={triage['path']}"
        )
    except Exception as exc:  # 样例准备不应阻断服务启动；demo 接口仍会惰性合成
        print(f"[prepare_samples] WARNING: 送检临界样例生成失败（可由 /demo/inspection-triage 惰性生成）: "
              f"{type(exc).__name__}: {exc}")

    print("[prepare_samples] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
