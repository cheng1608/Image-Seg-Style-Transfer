"""
完整图像处理 pipeline
  1. 图像分割 (SAM) — 前景提取 + mask 生成
  2. 前景合成 — 将提取的前景合成到新背景
  3. 风格迁移 (AdaIN) — 内容图像 + 艺术风格 → 风格化结果
  4. 生成实验对比总览图

首次运行会自动下载所需素材图片。
"""

import os
import sys
import time
import urllib.request
import io
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from pathlib import Path

os.chdir(Path(__file__).parent)
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# ──────────────────────────────────────────────
#  配置
# ──────────────────────────────────────────────

DATA_DIR = Path("data")        # 输入素材
OUTPUT_DIR = Path("outputs")   # 处理结果
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# 要下载的素材图片 URL（Unsplash 免费图 + WikiArt 名画）
IMAGE_SOURCES = {
    "cat.jpg": [
        "https://images.unsplash.com/photo-1514888286974-6c03e2ca1dba?w=800&q=80",
    ],
    "bird.jpg": [
        "https://images.unsplash.com/photo-1444464666168-49d633b86797?w=800&q=80",
    ],
    "flower.jpg": [
        "https://images.unsplash.com/photo-1504208434309-cb69f4fe52b0?w=800&q=80",
    ],
    "bg_beach.jpg": [
        "https://images.unsplash.com/photo-1507525428034-b723cf961d3e?w=800&q=80",
    ],
    "bg_city.jpg": [
        "https://images.unsplash.com/photo-1444723121867-7a241cacace9?w=800&q=80",
    ],
    "style_abstract.jpg": [
        "https://images.unsplash.com/photo-1541701494587-cb58502866ab?w=800&q=80",
    ],
    "style_painting.jpg": [
        "https://images.unsplash.com/photo-1579783902614-a3fb3927b6a5?w=800&q=80",
    ],
    "scene.jpg": [
        "https://images.unsplash.com/photo-1472214103451-9374bd1c798e?w=800&q=80",
    ],
}


# ──────────────────────────────────────────────
#  工具函数
# ──────────────────────────────────────────────

def download_image(url, dest, timeout=30):
    """从 URL 下载图片，带 User-Agent"""
    opener = urllib.request.build_opener()
    opener.addheaders = [("User-Agent", "Mozilla/5.0")]
    try:
        resp = opener.open(url, timeout=timeout)
        data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        img = Image.open(dest)
        img.verify()
        img = Image.open(dest)
        return img.size
    except Exception as e:
        print(f"    下载失败: {e}")
        if os.path.exists(dest):
            os.remove(dest)
        return None


def download_all_images():
    """下载所有素材图片（已有则跳过）"""
    print("=" * 60)
    print("准备素材图片...")
    print("=" * 60)

    for name, urls in IMAGE_SOURCES.items():
        dest = DATA_DIR / name
        if dest.exists():
            try:
                img = Image.open(dest)
                print(f"  [OK] {name}  已有 ({img.size[0]}x{img.size[1]})")
                continue
            except Exception:
                dest.unlink()

        print(f"  下载 {name} ...")
        for url in urls:
            size = download_image(url, dest)
            if size:
                print(f"    -> {size[0]}x{size[1]}")
                break
            print("    尝试下一个源...")
        else:
            print(f"    [FAIL] {name} 全部源下载失败")

    print()


def create_fallback_images():
    """如果某些素材下载失败，生成合成替代图"""
    needed = []
    for name in IMAGE_SOURCES:
        if not (DATA_DIR / name).exists():
            needed.append(name)

    if not needed:
        return

    print("为缺失素材生成合成替代图...")
    for name in needed:
        if name == "cat.jpg":
            img = Image.new("RGB", (512, 512), color=(180, 200, 220))
            draw = ImageDraw.Draw(img)
            # 简单画猫的形状
            draw.ellipse([156, 100, 356, 300], fill=(255, 180, 100))
            draw.ellipse([180, 120, 240, 180], fill=(255, 200, 150))
            draw.ellipse([272, 120, 332, 180], fill=(255, 200, 150))
            draw.ellipse([206, 180, 306, 300], fill=(255, 220, 180))
            draw.ellipse([220, 200, 240, 220], fill=(0, 0, 0))
            draw.ellipse([272, 200, 292, 220], fill=(0, 0, 0))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        elif name == "bird.jpg":
            img = Image.new("RGB", (512, 512), color=(135, 206, 235))
            draw = ImageDraw.Draw(img)
            draw.ellipse([200, 180, 312, 292], fill=(255, 80, 80))
            draw.polygon([(180, 240), (140, 200), (180, 200)], fill=(255, 200, 50))
            draw.ellipse([260, 210, 275, 225], fill=(0, 0, 0))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        elif name == "flower.jpg":
            img = Image.new("RGB", (512, 512), color=(100, 150, 100))
            draw = ImageDraw.Draw(img)
            for angle in range(0, 360, 45):
                import math
                cx = 256 + int(80 * math.cos(math.radians(angle)))
                cy = 256 + int(80 * math.sin(math.radians(angle)))
                draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], fill=(255, 255, 100))
            draw.ellipse([226, 226, 286, 286], fill=(200, 150, 50))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        elif name.startswith("bg_"):
            img = Image.new("RGB", (512, 512), (200, 200, 200))
            draw = ImageDraw.Draw(img)
            for i in range(20):
                offset = i * 26
                draw.rectangle([offset, 0, offset + 13, 512], fill=(180, 190, 210))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        elif name.startswith("style_"):
            img = Image.new("RGB", (512, 512), (30, 30, 60))
            draw = ImageDraw.Draw(img)
            import math
            for y in range(512):
                for x in range(512):
                    v = int(128 + 127 * math.sin(x * 0.04 + y * 0.03))
                    draw.point((x, y), fill=((v + 60) % 256, (v * 2) % 256, (v + 140) % 256))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        elif name == "scene.jpg":
            img = Image.new("RGB", (512, 512), (255, 245, 230))
            draw = ImageDraw.Draw(img)
            draw.rectangle([0, 350, 512, 512], fill=(34, 139, 34))
            draw.rectangle([0, 200, 512, 350], fill=(135, 206, 235))
            draw.ellipse([380, 40, 490, 150], fill=(255, 255, 0))
            draw.rectangle([120, 260, 220, 350], fill=(139, 69, 19))
            draw.polygon([(110, 260), (170, 210), (230, 260)], fill=(255, 0, 0))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (合成)")

        else:
            img = Image.new("RGB", (512, 512), (128, 128, 128))
            img.save(DATA_DIR / name)
            print(f"  -> {name} (灰色占位)")

    print()


def add_label(img_np, text, pos=(10, 10)):
    """在 numpy 图像上叠加文字标签"""
    pil = Image.fromarray(img_np)
    draw = ImageDraw.Draw(pil)
    draw.rectangle(
        [pos[0], pos[1], pos[0] + len(text) * 12, pos[1] + 28],
        fill=(0, 0, 0, 160),
    )
    draw.text((pos[0] + 4, pos[1] + 4), text, fill=(255, 255, 255))
    return np.array(pil)


def create_summary(images, labels, output_path, cols=4, thumb_size=300):
    """将多张图拼接成带标签的总览图"""
    rows = []
    for i in range(0, len(images), cols):
        row_imgs = []
        for j in range(cols):
            idx = i + j
            if idx < len(images):
                img = cv2.imread(str(images[idx]))
                if img is not None:
                    img = cv2.resize(img, (thumb_size, thumb_size))
                    img = add_label(img, labels[idx])
                else:
                    img = np.zeros((thumb_size, thumb_size, 3), dtype=np.uint8)
            else:
                img = np.zeros((thumb_size, thumb_size, 3), dtype=np.uint8)
            row_imgs.append(img)
        rows.append(np.hstack(row_imgs))
    result = np.vstack(rows)
    cv2.imwrite(str(output_path), result)
    print(f"  -> {output_path.name}")


# ──────────────────────────────────────────────
#  Step 1: 图像分割 (SAM)
# ──────────────────────────────────────────────

def run_segmentation():
    print("=" * 60)
    print("Step 1: SAM 图像分割")
    print("=" * 60)

    from modules.segmentation import SegmentationModel

    model = SegmentationModel(model_type="vit_b")

    targets = [
        ("cat.jpg", "cat"),
        ("bird.jpg", "bird"),
        ("flower.jpg", "flower"),
    ]

    fg_cache = {}

    for img_name, label in targets:
        img_path = DATA_DIR / img_name
        if not img_path.exists():
            print(f"  [{label}] {img_name} 不存在，跳过")
            continue

        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        # 自动分割
        mask = model.segment_auto(img_rgb)
        fg_pct = 100 * mask.sum() / mask.size

        # 面积太小则用中心点击兜底
        if fg_pct < 2.0:
            print(f"  [{label}] 自动分割仅 {fg_pct:.1f}%，改用中心点击")
            points = np.array([[w // 2, h // 2]])
            labels_arr = np.array([1])
            mask = model.segment_with_points(img_rgb, points, labels_arr)
            fg_pct = 100 * mask.sum() / mask.size

        # 提取前景
        fg = model.extract_foreground(img_bgr, mask)
        fg_cache[label] = fg

        # 保存结果
        cv2.imwrite(str(OUTPUT_DIR / f"mask_{label}.png"),
                    (mask.astype(np.uint8) * 255))
        cv2.imwrite(str(OUTPUT_DIR / f"foreground_{label}.png"), fg)

        # Mask 叠加可视化
        mask_color = np.zeros_like(img_bgr)
        mask_color[mask] = [0, 255, 0]
        overlay = cv2.addWeighted(img_bgr, 0.7, mask_color, 0.3, 0)
        cv2.imwrite(str(OUTPUT_DIR / f"mask_overlay_{label}.png"), overlay)

        print(f"  [{label}] {w}x{h}, 前景占比 = {fg_pct:.1f}%")

    # 返回第一个成功的前景用于后续合成
    primary = fg_cache.get("cat")
    if primary is None:
        primary = fg_cache.get("flower")
    if primary is None and fg_cache:
        primary = list(fg_cache.values())[0]
    return primary, fg_cache


# ──────────────────────────────────────────────
#  Step 2: 前景合成
# ──────────────────────────────────────────────

def run_composition(foreground):
    print()
    print("=" * 60)
    print("Step 2: 前景合成")
    print("=" * 60)

    from modules.composition import Compositor

    backgrounds = ["bg_beach.jpg", "bg_city.jpg"]

    for bg_name in backgrounds:
        bg_path = DATA_DIR / bg_name
        bg_bgr = cv2.imread(str(bg_path))
        if bg_bgr is None:
            print(f"  {bg_name}: 找不到，跳过")
            continue

        scale, (x, y) = Compositor.resize_to_fit(foreground, bg_bgr, max_ratio=0.5)
        bg_label = bg_name.replace("bg_", "").replace(".jpg", "")

        for harmonize in [True, False]:
            suffix = "harmony" if harmonize else "noharmony"
            result = Compositor.composite(
                foreground, bg_bgr,
                position=(x, y), scale=scale,
                edge_feather=5, harmonize=harmonize,
            )
            out_name = f"composite_{bg_label}_{suffix}.png"
            cv2.imwrite(str(OUTPUT_DIR / out_name), result)
            print(f"  -> {out_name}  (协调={'是' if harmonize else '否'})")


# ──────────────────────────────────────────────
#  Step 3: 风格迁移 (AdaIN)
# ──────────────────────────────────────────────

def run_style_transfer():
    print()
    print("=" * 60)
    print("Step 3: AdaIN 风格迁移")
    print("=" * 60)

    from modules.style_transfer import StyleTransferModel

    model = StyleTransferModel()

    content_path = DATA_DIR / "scene.jpg"
    if not content_path.exists():
        print("  内容图像 scene.jpg 不存在，跳过")
        return

    content_img = Image.open(content_path).convert("RGB")

    style_files = ["style_abstract.jpg", "style_painting.jpg"]

    for style_file in style_files:
        style_path = DATA_DIR / style_file
        if not style_path.exists():
            continue

        style_img = Image.open(style_path).convert("RGB")
        style_name = style_path.stem

        for alpha in [0.4, 0.8]:
            t0 = time.time()
            result = model.transfer(content_img, style_img, alpha=alpha)
            elapsed = (time.time() - t0) * 1000
            out_name = f"stylized_{style_name}_a{int(alpha * 100)}.png"
            result.save(OUTPUT_DIR / out_name)
            print(f"  -> {out_name}  ({elapsed:.0f}ms)")

        # 保留颜色模式
        result = model.transfer(content_img, style_img, alpha=0.8, preserve_color=True)
        out_name = f"stylized_{style_name}_preserve.png"
        result.save(OUTPUT_DIR / out_name)
        print(f"  -> {out_name}")


# ──────────────────────────────────────────────
#  Step 4: 生成实验总览图
# ──────────────────────────────────────────────

def generate_summaries():
    print()
    print("=" * 60)
    print("Step 4: 生成实验对比总览图")
    print("=" * 60)

    # 4a: 分割 + 合成流程总览
    create_summary(
        [
            DATA_DIR / "cat.jpg",
            OUTPUT_DIR / "mask_overlay_cat.png",
            OUTPUT_DIR / "foreground_cat.png",
            OUTPUT_DIR / "composite_beach_harmony.png",
            DATA_DIR / "cat.jpg",
            OUTPUT_DIR / "mask_overlay_cat.png",
            OUTPUT_DIR / "foreground_cat.png",
            OUTPUT_DIR / "composite_city_harmony.png",
        ],
        [
            "(a) 原图", "(b) SAM Mask",
            "(c) 提取前景", "(d) 合成到海滩",
            "(a) 原图", "(b) SAM Mask",
            "(c) 提取前景", "(d) 合成到城市",
        ],
        OUTPUT_DIR / "summary_segmentation.png",
        cols=4,
    )

    # 4b: 颜色协调对比
    create_summary(
        [
            OUTPUT_DIR / "composite_beach_noharmony.png",
            OUTPUT_DIR / "composite_beach_harmony.png",
            OUTPUT_DIR / "composite_city_noharmony.png",
            OUTPUT_DIR / "composite_city_harmony.png",
        ],
        [
            "无颜色协调 — 海滩", "有颜色协调 — 海滩",
            "无颜色协调 — 城市", "有颜色协调 — 城市",
        ],
        OUTPUT_DIR / "summary_harmony.png",
        cols=2,
    )

    # 4c: 风格迁移总览
    create_summary(
        [
            DATA_DIR / "scene.jpg",
            OUTPUT_DIR / "stylized_style_abstract_a40.png",
            OUTPUT_DIR / "stylized_style_abstract_a80.png",
            OUTPUT_DIR / "stylized_style_abstract_preserve.png",
            DATA_DIR / "scene.jpg",
            OUTPUT_DIR / "stylized_style_painting_a40.png",
            OUTPUT_DIR / "stylized_style_painting_a80.png",
            OUTPUT_DIR / "stylized_style_painting_preserve.png",
        ],
        [
            "原图", "α=0.4", "α=0.8", "α=0.8 保留颜色",
            "原图", "α=0.4", "α=0.8", "α=0.8 保留颜色",
        ],
        OUTPUT_DIR / "summary_style_transfer.png",
        cols=4,
    )


# ──────────────────────────────────────────────
#  主入口
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("╔" + "═" * 58 + "╗")
    print("║  多任务图像处理系统 — Pipeline                       ║")
    print("║  SAM 分割 · 前景合成 · AdaIN 风格迁移                ║")
    print("╚" + "═" * 58 + "╝")
    print()

    # 准备素材
    download_all_images()
    create_fallback_images()

    # Step 1: 分割
    foreground, fg_cache = run_segmentation()
    if foreground is None:
        print("ERROR: Segmentation failed, cannot continue")
        sys.exit(1)

    # Step 2: 合成
    run_composition(foreground)

    # Step 3: 风格迁移
    run_style_transfer()

    # Step 4: 总览图
    generate_summaries()

    # 完成
    print()
    print("=" * 60)
    print("Pipeline completed!")
    print(f"输入素材: {DATA_DIR.absolute()}")
    print(f"输出结果: {OUTPUT_DIR.absolute()}")
    print()
    for f in sorted(OUTPUT_DIR.glob("*")):
        size_kb = f.stat().st_size / 1024
        print(f"  {f.name:45s} {size_kb:8.1f} KB")
