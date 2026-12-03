"""把 art-source 下的 PNG 无损转换为 WebP（像素零差异）。

用法：
    python tools/convert_art_to_webp.py            # 转换（保留原 PNG）
    python tools/convert_art_to_webp.py --delete   # 转换并删除原 PNG（确认校验通过后）

说明：
- WebP lossless 对 RGBA/RGB/GRAY 均无损，像素与 PNG 完全一致。
- 只处理 .png；.jpeg/.gif 保持原样（JPEG 本身有损，GIF 可能是动画）。
- 转换后逐像素校验，任一像素不一致立即报错并中止。
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageChops

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "art-source"


def convert_one(path: Path, delete: bool) -> tuple[int, int]:
    with Image.open(path) as im:
        # 无损 WebP 完整保留 alpha 与像素值
        buf = io.BytesIO()
        im.save(buf, format="WEBP", lossless=True, method=6)
        webp_bytes = buf.getvalue()
        out = Path(str(path.with_suffix(".webp")))

        # 逐像素校验：解码回来看是否和原图完全一致
        with Image.open(io.BytesIO(webp_bytes)) as back:
            if back.mode != im.mode:
                # 部分模式（如 P 调色板）会被 WebP 统一，转成 RGBA 再比
                a = im.convert("RGBA")
                b = back.convert("RGBA")
            else:
                a, b = im, back
            diff = ImageChops.difference(a, b)
            if diff.getbbox() is not None:
                raise RuntimeError(f"像素校验失败：{path}")

        out.write_bytes(webp_bytes)
        old_size = path.stat().st_size
        new_size = out.stat().st_size
        if delete:
            path.unlink()
        return old_size, new_size


def main() -> None:
    ap = argparse.ArgumentParser(description="art-source PNG → 无损 WebP")
    ap.add_argument("--delete", action="store_true", help="校验通过后删除原 PNG")
    args = ap.parse_args()

    pngs = sorted(ART.rglob("*.png"))
    if not pngs:
        raise SystemExit(f"没有找到 PNG：{ART}")

    old_total = new_total = 0
    ok = 0
    for i, p in enumerate(pngs, 1):
        try:
            o, n = convert_one(p, args.delete)
        except Exception as exc:
            raise SystemExit(f"转换失败（第 {i}/{len(pngs)} 张）：{p}\n{exc}")
        old_total += o
        new_total += n
        ok += 1
        if i % 50 == 0 or i == len(pngs):
            print(f"[{i}/{len(pngs)}] 已处理，累计 {old_total/1048576:.1f} → {new_total/1048576:.1f} MB")

    print(f"完成：{ok} 张 PNG → 无损 WebP")
    print(f"体积：{old_total/1048576:.1f} MB → {new_total/1048576:.1f} MB "
          f"（{new_total/old_total*100:.0f}%，节省 {(1-new_total/old_total)*100:.0f}%）")
    print("所有图片已通过逐像素校验，画面零损失。")


if __name__ == "__main__":
    main()
