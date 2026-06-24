# 多任务图像处理系统

深度学习驱动的图像分割、前景合成与实时风格迁移系统。

## 项目简介

本系统集成两大核心功能模块：

| 模块 | 功能 | 核心技术 |
|------|------|----------|
| 前景分割 & 合成 | 自动提取图像前景物体，合成到新背景 | SAM (Segment Anything Model) |
| 实时风格迁移 | 毫秒级将任意图像转换为指定艺术风格 | AdaIN (Adaptive Instance Normalization) |

## 系统要求

- **Python**: 3.9+
- **OS**: Windows / Linux / macOS
- **GPU (推荐)**: CUDA 11.8+, 8GB+ VRAM
- **CPU 也可运行**，速度较慢但可正常工作

## 快速开始

### 1. 创建虚拟环境

```bash
# 创建并激活虚拟环境
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 下载预训练模型

```bash
python utils/download_models.py
```

将下载三个模型文件到 `models/` 目录：
- `sam_vit_b_01ec64.pth` (~375 MB) — SAM 分割模型
- `vgg_normalised.pth` (~76 MB) — AdaIN VGG-19 编码器
- `decoder.pth` (~13 MB) — AdaIN 风格迁移解码器

### 4. 运行

**Web 交互界面：**
```bash
python app.py
```
浏览器打开 `http://localhost:7860` 即可使用。

**命令行 Pipeline**（一键运行完整流程）：
```bash
python run.py
```
自动下载素材 → 分割 → 合成 → 风格迁移 → 生成对比总览图，结果保存在 `outputs/`。

## 项目结构

```
HW2/
├── README.md                    # 本文档
├── requirements.txt             # Python 依赖
├── app.py                       # Gradio Web 交互界面
├── run.py                       # 命令行 Pipeline（分割→合成→风格迁移）
├── modules/
│   ├── __init__.py
│   ├── segmentation.py          # SAM 图像分割模块
│   ├── composition.py           # 前景-背景合成模块
│   └── style_transfer.py        # AdaIN 风格迁移模块
├── utils/
│   ├── __init__.py
│   └── download_models.py       # 模型权重下载工具
├── models/                      # 预训练模型存储（需下载）
├── data/                        # 输入素材（自动下载）
└── outputs/                     # 处理结果
```

## 使用指南

### 功能一：前景分割 & 背景合成

1. **上传图像** → 选择要处理的照片
2. **选择分割模式**：
   - 自动分割：自动检测并提取画面中心的主要物体
   - 点击选择：在图像上点击来指定要提取的物体
   - 框选区域：用矩形框选目标物体
3. **（可选）上传背景** → 选择新的背景图像
4. **调整参数**：
   - 边缘羽化：柔化前景边缘，使合成更自然
   - 颜色协调：自动调整前景色调匹配背景
   - 缩放/偏移：调整前景在背景中的位置和大小
5. **点击「开始处理」** → 查看结果

### 功能二：实时风格迁移

1. **上传内容图像** → 你想风格化的照片，或点击摄像头图标开启实时视频
2. **上传风格图像** → 如梵高《星空》、浮世绘、水彩纹理等
3. **调整参数**：
   - 风格强度：0（原图）~ 1（完全风格化）
   - 保留颜色：保持内容图像的颜色不被风格改变
4. **点击「风格迁移」** → 查看结果（含推理耗时 + GPU 显存占用）
5. 批量处理：展开折叠面板，上传多张图片 -> 一键生成原图/风格化对比网格

> 风格迁移在 GPU (RTX 4060) 上约 130-200ms/帧，CPU 上约 1.7-2.2 秒/帧。GPU 加速约 12x。

## 技术原理

### 图像分割 (SAM)

Segment Anything Model (Meta AI, 2023) 是一个零样本分割大模型：
- 基于 Vision Transformer (ViT) 的图像编码器
- 支持点、框、文本等多种提示方式
- 无需额外训练即可分割任意物体

本系统使用 ViT-Base 版本平衡速度与精度。

### 前景合成

1. SAM 生成精确的物体 mask
2. Alpha 通道提取前景 (RGBA)
3. 高斯模糊羽化边缘，消除锯齿
4. LAB 色彩空间协调，匹配背景色调
5. Alpha 混合公式：`C = F × α + B × (1 - α)`

### 风格迁移 (AdaIN)

Adaptive Instance Normalization (Huang & Belongie, ICCV 2017)：

```
AdaIN(x, y) = σ(y) × (x - μ(x)) / σ(x) + μ(y)
```

- **编码器**：VGG-19 提取内容和风格特征（relu4_1 层）
- **AdaIN 层**：将内容特征的通道级统计量对齐到风格特征
- **解码器**：镜像 VGG 结构，从风格化特征重建图像
- **推理**：仅需一次前向传播，无需逐图迭代优化。GPU 约 130–200ms/帧，支持摄像头实时视频流和批量处理

## 参考文献

1. Kirillov, A., et al. "Segment Anything." ICCV, 2023.
2. Huang, X., & Belongie, S. "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization." ICCV, 2017.
3. Simonyan, K., & Zisserman, A. "Very Deep Convolutional Networks for Large-Scale Image Recognition." ICLR, 2015.

## 参考文献

1. Kirillov, A., et al. "Segment Anything." ICCV, 2023.
2. Huang, X., & Belongie, S. "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization." ICCV, 2017.
3. Simonyan, K., & Zisserman, A. "Very Deep Convolutional Networks for Large-Scale Image Recognition." ICLR, 2015.
