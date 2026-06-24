"""
模型权重下载工具
下载 SAM 权重、AdaIN VGG 编码器与解码器权重
"""
import os
import sys
import urllib.request
from pathlib import Path

# 修复 Windows GBK 控制台编码问题
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# 模型下载 URL — 多源自动切换，适配国内网络
MODEL_URLS = {
    "sam_vit_b_01ec64.pth": [
        "https://hf-mirror.com/facebook/sam-vit-base/resolve/main/sam_vit_b_01ec64.pth",
        "https://huggingface.co/facebook/sam-vit-base/resolve/main/sam_vit_b_01ec64.pth",
    ],
    "vgg_normalised.pth": [
        "https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/vgg_normalised.pth",
        "https://huggingface.co/cs-chan/AdaIN-pytorch/resolve/main/vgg_normalised.pth",
        "https://hf-mirror.com/cs-chan/AdaIN-pytorch/resolve/main/vgg_normalised.pth",
    ],
    "decoder.pth": [
        "https://github.com/naoto0804/pytorch-AdaIN/releases/download/v0.0.0/decoder.pth",
        "https://huggingface.co/cs-chan/AdaIN-pytorch/resolve/main/decoder.pth",
        "https://hf-mirror.com/cs-chan/AdaIN-pytorch/resolve/main/decoder.pth",
    ],
}


def get_models_dir() -> str:
    project_root = Path(__file__).parent.parent
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    return str(models_dir)


def download_file(url: str, dest_path: str) -> bool:
    """下载文件，带 User-Agent 和重定向处理"""
    try:
        print(f"  来源: {url}")

        # 构建带 User-Agent 的 opener（HuggingFace 需要）
        opener = urllib.request.build_opener(
            urllib.request.HTTPRedirectHandler(),
            urllib.request.HTTPSHandler(),
        )
        opener.addheaders = [("User-Agent", "Mozilla/5.0")]

        # 先发 HEAD 请求获取文件大小
        req = urllib.request.Request(url, method="HEAD")
        resp = opener.open(req, timeout=30)
        # 跟踪重定向后的最终 URL
        final_url = resp.geturl()
        total_size = int(resp.headers.get("Content-Length", 0))
        resp.close()

        if total_size > 0:
            print(f"  大小: {total_size / (1024*1024):.1f} MB")
        else:
            print("  大小: 未知")

        # 使用最终 URL 开始下载
        req = urllib.request.Request(final_url)
        resp = opener.open(req, timeout=60)

        downloaded = 0
        chunk_size = 8192
        with open(dest_path, "wb") as f:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    pct = min(100, downloaded * 100 / total_size)
                    sys.stdout.write(
                        f"\r  {downloaded / (1024*1024):.1f}MB / "
                        f"{total_size / (1024*1024):.1f}MB ({pct:.0f}%)"
                    )
                    sys.stdout.flush()
        resp.close()
        print("\n  完成!")
        return True

    except Exception as e:
        print(f"\n  失败: {str(e)[:100]}")
        if os.path.exists(dest_path):
            os.remove(dest_path)
        return False


def download_all(models_dir: str = None):
    if models_dir is None:
        models_dir = get_models_dir()

    print("=" * 60)
    print("模型权重下载")
    print(f"目标: {models_dir}")
    print("=" * 60)

    min_sizes = {
        "sam_vit_b_01ec64.pth": 350 * 1024 * 1024,
        "vgg_normalised.pth": 70 * 1024 * 1024,
        "decoder.pth": 10 * 1024 * 1024,
    }
    failed = []

    for filename, urls in MODEL_URLS.items():
        dest = os.path.join(models_dir, filename)

        if os.path.exists(dest) and os.path.getsize(dest) >= min_sizes.get(filename, 0):
            size_mb = os.path.getsize(dest) / (1024 * 1024)
            print(f"\n[OK] {filename} 已存在 ({size_mb:.1f} MB)")
            continue
        elif os.path.exists(dest):
            print(f"\n[!] {filename} 文件不完整，重新下载")
            os.remove(dest)

        print(f"\n>>> 下载 {filename} ...")
        success = False
        for url in urls:
            success = download_file(url, dest)
            if success:
                break
            print("  尝试下一个源...")

        if not success:
            failed.append(filename)

    print()
    print("=" * 60)
    if failed:
        print(f"[FAIL] 下载失败: {', '.join(failed)}")
        print("\n请手动下载并放入 models/ 目录:")
        for name in failed:
            print(f"  - {name}")
        sys.exit(1)
    else:
        print("[OK] 所有模型就绪!")


if __name__ == "__main__":
    download_all()
