"""
多任务图像处理系统 - Web 界面

功能:
  1. 图像分割 + 前景提取 + 背景合成
  2. 实时图像风格迁移 (AdaIN) — 支持摄像头 & 批量处理

基于 Gradio Blocks 构建，支持 GPU 加速。
"""

import os
import sys
import time
import gradio as gr
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
import cv2
import torch


# ──────────────────────────────────────────────
#  延迟加载模型（按需初始化以加速启动）
# ──────────────────────────────────────────────

_seg_model = None
_style_model = None


def get_seg_model():
    global _seg_model
    if _seg_model is None:
        from modules.segmentation import SegmentationModel
        _seg_model = SegmentationModel(model_type="vit_b")
    return _seg_model


def get_style_model():
    global _style_model
    if _style_model is None:
        from modules.style_transfer import StyleTransferModel
        _style_model = StyleTransferModel()
    return _style_model


def get_gpu_info() -> str:
    """获取 GPU 设备名称和显存信息"""
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total_mb = torch.cuda.get_device_properties(0).total_memory / 1024**2
        return f"{name} ({total_mb:.0f} MB)"
    return "CPU"


def get_perf_info(elapsed_ms: float) -> str:
    """生成推理性能信息字符串"""
    if torch.cuda.is_available():
        mem_used = torch.cuda.max_memory_allocated() / 1024**2
        torch.cuda.reset_peak_memory_stats()
        return (
            f"推理耗时: {elapsed_ms:.0f} ms  |  "
            f"GPU 显存峰值: {mem_used:.0f} MB  |  "
            f"设备: {torch.cuda.get_device_name(0)}"
        )
    else:
        return f"推理耗时: {elapsed_ms:.0f} ms  |  设备: CPU"


# ──────────────────────────────────────────────
#  Tab 1: 前景分割 + 背景合成
# ──────────────────────────────────────────────

def process_segmentation(
    input_image: Image.Image,
    mode: str,
    point_x: float,
    point_y: float,
    box_x1: float,
    box_y1: float,
    box_x2: float,
    box_y2: float,
    feather: int,
    harmonize: bool,
    blend_mode: str,
    background_image: Image.Image,
    scale_pct: float,
    offset_x: float,
    offset_y: float,
) -> tuple:
    """处理分割 + 合成请求"""
    if input_image is None:
        raise gr.Error("请先上传图像")

    try:
        model = get_seg_model()
    except FileNotFoundError as e:
        raise gr.Error(
            f"VGG-19 模型加载失败，请检查 torchvision 安装:\n"
            f"  pip install torchvision\n\n详情: {e}"
        )

    # 转换为 numpy
    img_np = np.array(input_image.convert("RGB"))
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    h, w = img_np.shape[:2]

    # 根据模式生成 mask
    if mode == "auto":
        mask = model.segment_auto(img_np)
    elif mode == "point":
        px = int(point_x * w / 100)
        py = int(point_y * h / 100)
        points = np.array([[px, py]])
        labels = np.array([1])
        mask = model.segment_with_points(img_np, points, labels)
    elif mode == "box":
        box = np.array([
            int(box_x1 * w / 100),
            int(box_y1 * h / 100),
            int(box_x2 * w / 100),
            int(box_y2 * h / 100),
        ])
        mask = model.segment_with_box(img_np, box)
    else:
        raise gr.Error(f"未知模式: {mode}")

    # 提取前景 (RGBA)
    foreground = model.extract_foreground(img_bgr, mask)

    # 合成到背景
    from modules.composition import Compositor

    if background_image is not None:
        bg_np = np.array(background_image.convert("RGB"))
        bg_bgr = cv2.cvtColor(bg_np, cv2.COLOR_RGB2BGR)
    else:
        # 默认白色背景
        bg_bgr = np.ones((h, w, 3), dtype=np.uint8) * 255

    # 计算位置和缩放
    fg_h, fg_w = foreground.shape[:2]
    bg_h, bg_w = bg_bgr.shape[:2]

    scale = scale_pct / 100.0
    x = int(offset_x * bg_w / 100)
    y = int(offset_y * bg_h / 100)

    if blend_mode == "poisson":
        # Poisson blending: use seamlessClone
        # Prepare foreground RGB and mask at correct scale
        fg_for_poisson = foreground.copy()
        if scale != 1.0:
            new_w = int(fg_for_poisson.shape[1] * scale)
            new_h = int(fg_for_poisson.shape[0] * scale)
            fg_for_poisson = cv2.resize(fg_for_poisson, (new_w, new_h),
                                        interpolation=cv2.INTER_LANCZOS4)
        # feather the mask slightly for smoother Poisson transition
        mask_for_poisson = (mask.astype(np.float32) * 255).astype(np.uint8)
        if feather > 0:
            k = feather * 2 + 1
            mask_for_poisson = cv2.GaussianBlur(mask_for_poisson, (k, k), feather)
            mask_for_poisson = (mask_for_poisson > 127).astype(np.uint8) * 255
        composite = Compositor.composite_poisson(
            fg_for_poisson, bg_bgr, mask_for_poisson,
            position=(x, y), scale=1.0, clone_type="normal",
        )
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)
    else:
        composite = Compositor.composite(
            foreground,
            bg_bgr,
            position=(x, y),
            scale=scale,
            edge_feather=feather,
            harmonize=harmonize,
        )
        composite_rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)

    # mask 可视化
    mask_vis = np.zeros((h, w, 3), dtype=np.uint8)
    mask_vis[mask] = [0, 255, 0]
    mask_vis = cv2.addWeighted(img_np, 0.7, mask_vis, 0.3, 0)

    return (
        mask_vis,                                # mask 叠加
        Image.fromarray(mask.astype(np.uint8) * 255, "L"),  # 二值 mask
        Image.fromarray(foreground, "RGBA"),     # 提取的前景
        Image.fromarray(composite_rgb),          # 合成结果
    )


# ──────────────────────────────────────────────
#  Tab 2: 风格迁移 — 单张 & 摄像头 & 批量
# ──────────────────────────────────────────────

def _do_transfer(content_image: Image.Image, style_image: Image.Image,
                 alpha: float, preserve_color: bool) -> tuple:
    """核心风格迁移 (AdaIN), 返回 (结果图, 耗时ms)"""
    if style_image is None:
        raise gr.Error("请上传风格图像")

    model = get_style_model()

    content_img = content_image.copy()
    style_img = style_image.copy()

    t0 = time.time()
    result = model.transfer(content_img, style_img,
                            alpha=alpha, preserve_color=preserve_color)
    elapsed = (time.time() - t0) * 1000
    return result, elapsed


def process_style_transfer(
    content_image: Image.Image,
    style_image: Image.Image,
    alpha: float,
    preserve_color: bool,
) -> tuple:
    """单张 / 摄像头快照 风格迁移 (AdaIN)"""
    if content_image is None:
        raise gr.Error("请上传内容图像或开启摄像头")
    if style_image is None:
        raise gr.Error("请上传风格图像")

    try:
        get_style_model()
    except FileNotFoundError as e:
        raise gr.Error(
            f"AdaIN 模型未下载，请运行:\n"
            f"  python utils/download_models.py\n\n详情: {e}"
        )

    result, _ = _do_transfer(content_image, style_image,
                              alpha, preserve_color)
    return result


def process_batch(files, style_image, alpha, preserve_color):
    """批量处理：多张内容图像 → 风格迁移 → 拼接网格"""
    if not files:
        raise gr.Error("请上传至少一张图片")
    if style_image is None:
        raise gr.Error("请上传风格图像")

    try:
        model = get_style_model()
    except FileNotFoundError as e:
        raise gr.Error(f"模型未下载: {e}")

    # 调整风格图
    style_img = style_image.copy()
    if max(style_img.size) > 1024:
        ratio = 1024 / max(style_img.size)
        new_size = (int(style_img.size[0] * ratio), int(style_img.size[1] * ratio))
        style_img = style_img.resize(new_size, Image.LANCZOS)

    results = []
    total_elapsed = 0
    count = 0

    for f in files:
        try:
            content = Image.open(f.name if hasattr(f, 'name') else f).convert("RGB")
        except Exception:
            continue

        t0 = time.time()
        result = model.transfer(content, style_img,
                                alpha=alpha, preserve_color=preserve_color)
        elapsed = (time.time() - t0) * 1000
        total_elapsed += elapsed
        count += 1
        results.append(result)

    if not results:
        raise gr.Error("没有成功处理的图片")

    # 构建对比网格：每行 [原图, 风格化结果]
    thumb_h = 256
    rows = []
    for i, (f, result) in enumerate(zip(files, results)):
        try:
            original = Image.open(f.name if hasattr(f, 'name') else f).convert("RGB")
        except Exception:
            continue

        # 缩放到统一高度
        ow, oh = original.size
        scale = thumb_h / oh
        original = original.resize((int(ow * scale), thumb_h), Image.LANCZOS)
        result_thumb = result.copy()
        rw, rh = result_thumb.size
        r_scale = thumb_h / rh
        result_thumb = result_thumb.resize((int(rw * r_scale), thumb_h), Image.LANCZOS)

        # 加标签
        def label_img(img, text):
            draw = ImageDraw.Draw(img)
            tw = len(text) * 10
            draw.rectangle([4, 4, 4 + tw, 28], fill=(0, 0, 0, 160))
            draw.text((8, 6), text, fill=(255, 255, 255))
            return img

        original = label_img(original, "原图")
        result_thumb = label_img(result_thumb, f"α={alpha}")

        row = Image.new("RGB", (original.width + result_thumb.width + 10, thumb_h))
        row.paste(original, (0, 0))
        row.paste(result_thumb, (original.width + 10, 0))
        rows.append(row)

    if not rows:
        raise gr.Error("没有成功处理的图片")

    # 垂直拼接所有行
    total_h = sum(r.height for r in rows)
    max_w = max(r.width for r in rows)
    grid = Image.new("RGB", (max_w, total_h))
    y = 0
    for row in rows:
        grid.paste(row, (0, y))
        y += row.height

    return grid


# ──────────────────────────────────────────────
#  UI 布局
# ──────────────────────────────────────────────

CSS = """
.gradio-container { max-width: 1200px !important; }
.header { text-align: center; margin-bottom: 20px; }
.header h1 { font-size: 2em; margin: 0; }
.header p { color: #666; margin: 5px 0; }
.footer { text-align: center; color: #999; font-size: 0.85em; margin-top: 30px; }
.perf-bar {
    background: #f0f0f0; border-radius: 8px; padding: 8px 14px;
    font-family: monospace; font-size: 0.9em; color: #333;
}
"""


def create_ui():
    with gr.Blocks(title="多任务图像处理系统", css=CSS, theme=gr.themes.Soft()) as app:
        gr.HTML("""
        <div class="header">
          <h1>多任务图像处理系统</h1>
          <p>深度学习驱动的图像分割 · 前景合成 · 实时风格迁移</p>
        </div>
        """)

        with gr.Tabs():
            # ════════════════════ Tab 1 ════════════════════
            with gr.TabItem("前景分割 & 背景合成"):
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        input_img = gr.Image(
                            label="上传图像",
                            type="pil",
                            image_mode="RGB",
                            value="data/cat_photo.jpg",
                            height=350,
                        )
                    with gr.Column(scale=1):
                        bg_img = gr.Image(
                            label="背景图像（不传则用白色）",
                            type="pil",
                            image_mode="RGB",
                            value="data/bg_beach.jpg",
                            height=350,
                        )

                gr.Markdown("### 分割与合成设置")
                with gr.Row():
                    seg_mode = gr.Radio(
                        label="分割模式",
                        choices=[
                            ("自动分割（中心物体）", "auto"),
                            ("点击选择物体", "point"),
                            ("框选区域", "box"),
                        ],
                        value="auto",
                    )
                    blend_mode = gr.Radio(
                        label="融合方式",
                        choices=[
                            ("Alpha 混合", "alpha"),
                            ("泊松融合 (Poisson)", "poisson"),
                        ],
                        value="alpha",
                    )

                with gr.Group(visible=False) as point_group:
                    with gr.Row():
                        pt_x = gr.Slider(0, 100, 50, label="点击位置 X (%)")
                        pt_y = gr.Slider(0, 100, 50, label="点击位置 Y (%)")

                with gr.Group(visible=False) as box_group:
                    with gr.Row():
                        box_x1 = gr.Slider(0, 100, 20, label="框选 x1 (%)")
                        box_y1 = gr.Slider(0, 100, 20, label="框选 y1 (%)")
                    with gr.Row():
                        box_x2 = gr.Slider(0, 100, 80, label="框选 x2 (%)")
                        box_y2 = gr.Slider(0, 100, 80, label="框选 y2 (%)")

                with gr.Row():
                    feather_slider = gr.Slider(
                        0, 20, 3, step=1, label="边缘羽化"
                    )
                    scale_slider = gr.Slider(
                        10, 200, 100, step=1, label="前景缩放 (%)"
                    )
                    off_x = gr.Slider(-50, 150, 0, step=1, label="X 偏移 (%)")
                    off_y = gr.Slider(-50, 150, 0, step=1, label="Y 偏移 (%)")
                with gr.Row():
                    harmonize_chk = gr.Checkbox(
                        True, label="颜色协调 (Alpha 混合时生效)"
                    )

                run_btn = gr.Button("开始处理", variant="primary", size="lg")

                gr.Markdown("### 处理结果")
                with gr.Row():
                    out_mask_overlay = gr.Image(
                        label="Mask 叠加", type="numpy", image_mode="RGB"
                    )
                    out_mask = gr.Image(
                        label="二值 Mask", type="pil", image_mode="L"
                    )
                with gr.Row():
                    out_foreground = gr.Image(
                        label="提取的前景 (RGBA)", type="pil", image_mode="RGBA"
                    )
                    out_composite = gr.Image(
                        label="合成结果", type="pil", image_mode="RGB"
                    )

                # 模式切换逻辑
                def on_mode_change(mode):
                    return (
                        gr.update(visible=(mode == "point")),
                        gr.update(visible=(mode == "box")),
                    )
                seg_mode.change(
                    on_mode_change,
                    inputs=[seg_mode],
                    outputs=[point_group, box_group],
                )

                run_btn.click(
                    process_segmentation,
                    inputs=[
                        input_img, seg_mode, pt_x, pt_y,
                        box_x1, box_y1, box_x2, box_y2,
                        feather_slider, harmonize_chk, blend_mode,
                        bg_img, scale_slider, off_x, off_y,
                    ],
                    outputs=[
                        out_mask_overlay, out_mask, out_foreground, out_composite,
                    ],
                )

            # ════════════════════ Tab 2 ════════════════════
            with gr.TabItem("实时风格迁移"):
                # --- 静态模式：上传图片 / 摄像头快照 ---
                gr.Markdown("### 静态 / 快照模式")
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1):
                        content_img = gr.Image(
                            label="上传照片或点开摄像头拍一张",
                            type="pil",
                            image_mode="RGB",
                            sources=["upload", "webcam"],
                            value="data/flower.jpg",
                            height=350,
                        )
                    with gr.Column(scale=1):
                        style_img = gr.Image(
                            label="上传风格参考图（如名画、纹理等）",
                            type="pil",
                            image_mode="RGB",
                            value="data/udnie.jpg",
                            height=350,
                        )

                with gr.Row():
                    alpha_slider = gr.Slider(
                        0.0, 1.0, 0.6, step=0.05,
                        label="风格强度（1=完全风格化，0=原图）",
                    )
                    preserve_color_chk = gr.Checkbox(
                        False, label="保留内容颜色"
                    )

                transfer_btn = gr.Button(
                    "风格迁移", variant="primary", size="lg"
                )

                gr.Markdown("### 风格化结果")
                out_stylized = gr.Image(
                    label="风格化结果", type="pil", image_mode="RGB",
                )
                transfer_btn.click(
                    process_style_transfer,
                    inputs=[content_img, style_img, alpha_slider, preserve_color_chk],
                    outputs=[out_stylized],
                )

                # --- 摄像头实时流式模式 ---
                with gr.Accordion("摄像头实时风格化 (Real-time Stream)", open=False):
                    gr.Markdown(
                        "1. 先在上方区域上传风格参考图。"
                        "2. 点开摄像头，画面会自动逐帧风格化并显示在右侧。"
                        "3. 关闭摄像头即可停止。(GPU 约 100-200ms/帧，约 5-10 FPS)"
                    )
                    with gr.Row():
                        with gr.Column(scale=1):
                            stream_webcam = gr.Image(
                                label="摄像头实时画面",
                                sources=["webcam"],
                                streaming=True,
                                type="pil",
                                image_mode="RGB",
                            )
                        with gr.Column(scale=1):
                            stream_result = gr.Image(
                                label="实时风格化结果", type="pil", image_mode="RGB",
                            )
                    with gr.Row():
                        stream_alpha = gr.Slider(
                            0.0, 1.0, 0.6, step=0.05,
                            label="风格强度",
                        )
                        stream_preserve = gr.Checkbox(
                            False, label="保留内容颜色"
                        )
                    stream_webcam.stream(
                        process_style_transfer,
                        inputs=[stream_webcam, style_img, stream_alpha, stream_preserve],
                        outputs=[stream_result],
                    )

                # ═══════════ 批量处理区 ═══════════
                with gr.Accordion("批量处理（多图 -> 风格迁移 -> 对比网格）", open=False):
                    gr.Markdown(
                        "上传多张内容图像，使用同一风格参考图批量风格化，"
                        "输出对比网格图。"
                    )
                    with gr.Row():
                        batch_files = gr.File(
                            label="选择多张图片",
                            file_count="multiple",
                            file_types=["image"],
                        )
                    with gr.Row():
                        batch_alpha = gr.Slider(
                            0.0, 1.0, 0.6, step=0.05,
                            label="风格强度（1=完全风格化，0=原图）",
                        )
                        batch_preserve = gr.Checkbox(
                            False, label="保留内容颜色"
                        )
                    batch_run_btn = gr.Button(
                        "批量处理", variant="primary"
                    )
                    batch_grid = gr.Image(
                        label="批量结果对比网格", type="pil", image_mode="RGB",
                    )

                    batch_run_btn.click(
                        process_batch,
                        inputs=[batch_files, style_img, batch_alpha, batch_preserve],
                        outputs=[batch_grid],
                    )

            # ════════════════════ Tab 3 ════════════════════
            with gr.TabItem("分区风格迁移"):
                gr.Markdown("点击「多边形标注」在弹出的画板上点击形成多边形选区，关闭画板后自动生成 Mask")

                content_img3 = gr.Image(label="内容图像", type="pil", image_mode="RGB", value="data/scene.jpg")

                gr.Markdown("---")
                regions_state = gr.State([])
                regions_display = gr.Textbox(label="已保存选区", value="暂无选区", interactive=False, lines=4)

                with gr.Row():
                    with gr.Column(scale=1):
                        new_style = gr.Image(label="风格图", type="pil", image_mode="RGB", value="data/udnie.jpg")
                    with gr.Column(scale=0):
                        new_alpha = gr.Slider(0.0, 1.0, 0.8, step=0.05, label="强度")
                        poly_btn = gr.Button("多边形标注", variant="primary", size="lg")
                        add_btn = gr.Button("+ 添加到选区列表", variant="secondary")

                poly_state = gr.State(None)  # stores the latest polygon mask

                with gr.Row():
                    process_btn = gr.Button("开始融合", variant="primary", size="lg")
                    clear_btn = gr.Button("清空全部", variant="secondary")

                multi_result = gr.Image(label="多风格融合结果", type="pil", image_mode="RGB")

                def open_polygon_annotator(content_img):
                    """Open a matplotlib window for polygon annotation on the content image"""
                    import matplotlib
                    matplotlib.use("TkAgg")
                    import matplotlib.pyplot as plt

                    if content_img is None:
                        raise gr.Error("请先上传内容图像")

                    content_np = np.array(content_img.convert("RGB"))
                    h, w = content_np.shape[:2]

                    points = []

                    fig, ax = plt.subplots(figsize=(10, 8))
                    ax.imshow(content_np)
                    ax.set_title("Click to add polygon vertices. Press ENTER to finish, ESC to cancel.")
                    line, = ax.plot([], [], "g-o", markersize=6, linewidth=2)
                    scatter = ax.scatter([], [], c="red", s=80, zorder=5)

                    def redraw():
                        if points:
                            xs, ys = zip(*points)
                            line.set_data(xs, ys)
                            scatter.set_offsets(list(zip(xs, ys)))
                            # close polygon visually
                            if len(points) > 2:
                                line.set_data(list(xs) + [xs[0]], list(ys) + [ys[0]])
                        fig.canvas.draw_idle()

                    def onclick(event):
                        if event.xdata is None or event.ydata is None:
                            return
                        px, py = int(event.xdata), int(event.ydata)
                        points.append((px, py))
                        redraw()

                    def onkey(event):
                        if event.key == "enter":
                            plt.close(fig)

                    fig.canvas.mpl_connect("button_press_event", onclick)
                    fig.canvas.mpl_connect("key_press_event", onkey)
                    plt.show(block=True)

                    if len(points) < 3:
                        return None, np.zeros((h, w), dtype=np.uint8)

                    # Generate mask from polygon
                    poly = np.array(points, dtype=np.int32)
                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [poly], 255)
                    return mask, mask

                def save_region(mask_np, style_img, alpha, regions):
                    if mask_np is None or mask_np.sum() < 100:
                        raise gr.Error("请先用多边形标注工具创建选区")
                    if style_img is None:
                        raise gr.Error("请上传风格图")

                    regions.append({
                        "mask": mask_np.tolist(), "shape": list(mask_np.shape),
                        "style": style_img.copy(), "alpha": float(alpha),
                    })
                    lines = [f"[{len(regions)}] area={np.array(r['mask']).sum()//255}px a={r['alpha']:.2f}" for r in regions]
                    return regions, "\n".join(lines) if lines else "暂无选区"

                def clear_all(regions):
                    regions.clear()
                    return regions, "暂无选区"

                def process_multi(content_img, regions):
                    if content_img is None: raise gr.Error("请上传内容图像")
                    if not regions: raise gr.Error("请至少添加一个选区")
                    model = get_style_model()
                    content_np = np.array(content_img.convert("RGB"))
                    result = content_np.copy().astype(np.float32)
                    for r in regions:
                        m = np.array(r["mask"], dtype=np.uint8)
                        # 高斯模糊羽化 mask 边缘，消除硬边过渡
                        m_blur = cv2.GaussianBlur(m.astype(np.float32), (21, 21), 7)
                        mf = m_blur / 255.0
                        if mf.shape[:2] != content_np.shape[:2]:
                            mp = Image.fromarray((mf * 255).astype(np.uint8))
                            mp = mp.resize((content_np.shape[1], content_np.shape[0]), Image.LANCZOS)
                            mf = np.array(mp).astype(np.float32) / 255.0
                        if mf.ndim == 2: mf = mf[:,:,np.newaxis]
                        sty = model.transfer(content_img, r["style"], alpha=r["alpha"])
                        result = mf * np.array(sty).astype(np.float32) + (1-mf) * result
                    return Image.fromarray(result.clip(0,255).astype(np.uint8))

                poly_btn.click(open_polygon_annotator,
                    inputs=[content_img3], outputs=[poly_state, poly_state])
                add_btn.click(save_region,
                    inputs=[poly_state, new_style, new_alpha, regions_state],
                    outputs=[regions_state, regions_display])
                clear_btn.click(clear_all,
                    inputs=[regions_state], outputs=[regions_state, regions_display])
                process_btn.click(process_multi,
                    inputs=[content_img3, regions_state], outputs=[multi_result])

        gr.HTML(f"""
        <div class="footer">
          <p>PyTorch · Gradio · OpenCV  |  推理设备: {get_gpu_info()}</p>
        </div>
        """)

    return app


if __name__ == "__main__":
    print("Warming up models on GPU...")
    print(f"  Device: {get_gpu_info()}")
    try:
        t0 = time.time()
        get_seg_model()
        print(f"  SAM loaded in {time.time() - t0:.1f}s")
        t0 = time.time()
        get_style_model()
        print(f"  AdaIN loaded in {time.time() - t0:.1f}s")
        print("Models ready.")
    except FileNotFoundError as e:
        print(f"  Model file missing: {e}")
        print("  Run: python utils/download_models.py")

    app = create_ui()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
