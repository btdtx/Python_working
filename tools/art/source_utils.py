"""art-source 素材查找：优先 .webp（无损转换后的格式），兼容 .png/.jpeg/.jpg。

art-source 下的 PNG 已用 tools/convert_art_to_webp.py 批量无损转成 WebP，
像素内容与原 PNG 完全一致（逐像素校验过）。本 helper 让素材处理脚本
不必关心素材实际后缀——按「无后缀路径」查找即可。
"""
from __future__ import annotations

import os

_EXTS = (".webp", ".png", ".jpeg", ".jpg")


def find_source(*parts: str) -> str:
    """按无后缀路径查找素材文件，返回实际存在文件的完整路径。"""
    base = os.path.join(*parts)
    for ext in _EXTS:
        path = base + ext
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"素材不存在: {base}（已尝试 {'、'.join(_EXTS)}）")
