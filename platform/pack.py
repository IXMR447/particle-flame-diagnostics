# -*- coding: utf-8 -*-
"""把平台打包成可以直接发给别人的发布包。

用法（在 D:\\AI 下运行）：

    python platform/pack.py --mode light   # 只有平台+代码，约 2 MB
    python platform/pack.py --mode demo    # 再加一组演示数据，约 40 MB
    python platform/pack.py --mode full    # 全部数据+可视化，约 470 MB

产物：
    D:\\AI\\dist\\颗粒-火焰耦合诊断平台-<mode>\\      （文件夹，可直接拷到 U 盘）
    D:\\AI\\dist\\颗粒-火焰耦合诊断平台-<mode>.zip   （压缩包，便于发送）

发布包里 config.json 全部用相对路径，别人解压到任何位置都能直接跑。
"""

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # D:\AI
PLATFORM = ROOT / "platform"
ATTACH = ROOT / "Altium_Designer_Public_25_8_1" / "附件材料"
DIST = ROOT / "dist"

SKIP_DIRS = {"__pycache__", ".venv", "runs", "dist", ".secrets"}
SKIP_SUFFIX = {".pyc", ".pyo"}
DEMO_DATASET = "组4"                                   # 帧数最少，演示最快

QUICK_START = """颗粒-火焰耦合诊断平台 · 快速开始
========================================

一、装环境（只做一次，需要联网）
    双击 install.bat
    它会创建 platform\\.venv 并安装 torch / ultralytics / opencv 等依赖。
    装完窗口会显示 "环境准备完成"。

二、启动
    双击 start.bat
    看到 "平台已启动: http://127.0.0.1:8765" 后，
    浏览器打开 http://127.0.0.1:8765

三、放权重（必须）
    页面右上角 YOLO-seg / SAM 两个下拉框旁边的 "上传"，
    分别选择 best.pt 和 sam_vit_b_01ec64.pth。
    权重不在发布包里，需要单独向项目组索取。

四、跑第一次
    左侧选数据集 → 右侧参数保持默认 → 点 "开始诊断"
    完成后自动跳到 "结果" 页，可以拖动帧滑块、切换图层。

五、目录说明
    platform\\      平台程序（server.py / web / engine）
    code\\          原始三个算法模块（颗粒检测、火焰分割、耦合分析）
    data\\          图像序列，每个子文件夹是一组
    viz\\           已有的可视化输出（轨迹视频、分割示例）
    platform\\models\\  上传的权重存在这里

六、出问题看哪里
    - 页面右上角的状态标签：红色说明依赖缺失，鼠标悬停看缺什么
    - 任务页的日志窗口：报错原文都在里面，可一键复制
    - platform\\config.json：路径和端口都在这里改
"""

INSTALL_BAT = r"""@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   颗粒-火焰耦合诊断平台 · 环境准备
echo ============================================
echo.

if exist "platform\.venv\Scripts\python.exe" (
    echo 检测到已存在的环境，跳过创建。
    goto install_deps
)

echo [1/3] 创建虚拟环境...
py -3.11 -m venv platform\.venv 2>nul
if not exist "platform\.venv\Scripts\python.exe" (
    python -m venv platform\.venv
)
if not exist "platform\.venv\Scripts\python.exe" (
    echo.
    echo [失败] 没找到可用的 Python，请先安装 Python 3.10 以上版本：
    echo        https://www.python.org/downloads/
    pause
    exit /b 1
)

:install_deps
echo [2/3] 升级 pip...
platform\.venv\Scripts\python.exe -m pip install -U pip -q

echo [3/3] 安装依赖（约 1 GB，可能需要 5-15 分钟）...
echo       先装 CPU 版 torch...
platform\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
    echo [提示] CPU 版安装失败，改用默认源重试...
    platform\.venv\Scripts\python.exe -m pip install torch torchvision
)

echo       再装其余依赖...
platform\.venv\Scripts\python.exe -m pip install -r requirements-base.txt
if errorlevel 1 (
    echo.
    echo [失败] 依赖安装失败，请检查网络后重试。
    pause
    exit /b 1
)

echo.
echo ============================================
echo   环境准备完成！现在可以双击 start.bat 启动
echo ============================================
pause
"""

START_BAT = r"""@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "platform\.venv\Scripts\python.exe" (
    echo [提示] 还没装环境，请先双击 install.bat
    pause
    exit /b 1
)
echo 正在启动平台，浏览器打开 http://127.0.0.1:8765
echo 关闭本窗口即停止服务。
echo.
platform\.venv\Scripts\python.exe platform\server.py
pause
"""

BASE_REQUIREMENTS = """ultralytics>=8.3.0
opencv-python>=4.8,<5
numpy>=1.24,<3
pandas>=2.0
openpyxl>=3.1
PyYAML>=6.0
matplotlib>=3.7
segment-anything
"""

MODELS_README = """把模型权重放在这个文件夹里，页面右上角的两个下拉框会自动识别。

需要两个文件：
  best.pt                  YOLO-seg 颗粒分割模型
  sam_vit_b_01ec64.pth     SAM 边界精修模型（约 375 MB）

也可以在页面上点 "上传" 直接选择文件，会自动存到本目录。
注意：如果 SAM 权重不是 vit_b，请在参数页把 "SAM 模型类型" 改成对应的 vit_l / vit_h。
"""


def copy_tree(src: Path, dst: Path, skip=SKIP_DIRS):
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.name in skip or item.suffix in SKIP_SUFFIX:
            continue
        target = dst / item.name
        if item.is_dir():
            copy_tree(item, target, skip)
        else:
            shutil.copy2(item, target)


def build(mode):
    name = f"颗粒-火焰耦合诊断平台-{mode}"
    out = DIST / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    # 1. 平台本体
    platform_dst = out / "platform"
    copy_tree(PLATFORM, platform_dst)
    for sub in ("models", "presets", "runs"):
        (platform_dst / sub).mkdir(exist_ok=True)
    (platform_dst / "config.json").write_text(json.dumps({
        "code_root": "../code",
        "data_root": "../data",
        "python_exe": ".venv/Scripts/python.exe",
        "host": "127.0.0.1",
        "port": 8765,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (platform_dst / "models" / "放权重到这里.txt").write_text(MODELS_README, encoding="utf-8")

    # 2. 原始算法代码
    copy_tree(ATTACH / "代码材料", out / "code")

    # 3. 数据
    if mode != "light":
        data_dst = out / "data"
        data_dst.mkdir()
        sources = [DEMO_DATASET] if mode == "demo" else sorted(
            p.name for p in (ATTACH / "数据原图").iterdir() if p.is_dir()
        )
        for name_dir in sources:
            shutil.copytree(ATTACH / "数据原图" / name_dir, data_dst / name_dir)
    else:
        (out / "data").mkdir()
        (out / "data" / "把图像序列放在这里.txt").write_text(
            "每一组数据一个子文件夹，里面放顺序命名的 bmp/jpg/png。\n"
            "原始数据在项目附件里：附件材料/数据原图/\n", encoding="utf-8")

    # 4. 可视化输出（只有完整包带）
    if mode == "full":
        copy_tree(ATTACH / "可视化输出", out / "viz")

    # 5. 说明与启动脚本
    shutil.copy2(PLATFORM / "使用说明.md", out / "使用说明.md")
    (out / "快速开始.txt").write_text(QUICK_START, encoding="utf-8")
    (out / "install.bat").write_text(INSTALL_BAT, encoding="utf-8")
    (out / "start.bat").write_text(START_BAT, encoding="utf-8")
    (out / "requirements-base.txt").write_text(BASE_REQUIREMENTS, encoding="utf-8")

    return out


def zip_dir(folder: Path) -> Path:
    archive = folder.with_suffix(".zip")
    if archive.exists():
        archive.unlink()
    count = sum(1 for _ in folder.rglob("*") if _.is_file())
    print(f"正在压缩 {count} 个文件…")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(folder.parent))
    return archive


def human(size):
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def main():
    parser = argparse.ArgumentParser(description="打包颗粒-火焰耦合诊断平台")
    parser.add_argument("--mode", choices=["light", "demo", "full"], default="demo",
                        help="light=仅程序；demo=加一组演示数据；full=全部数据与可视化")
    parser.add_argument("--no-zip", action="store_true", help="只生成文件夹，不压缩")
    args = parser.parse_args()

    if not PLATFORM.is_dir() or not ATTACH.is_dir():
        print(f"[错误] 找不到源目录：{PLATFORM} 或 {ATTACH}", file=sys.stderr)
        return 1

    DIST.mkdir(exist_ok=True)
    folder = build(args.mode)
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    print(f"已生成文件夹：{folder}  （{human(size)}）")

    if not args.no_zip:
        archive = zip_dir(folder)
        print(f"已生成压缩包：{archive}  （{human(archive.stat().st_size)}）")

    print("\n发给别人时，对方解压后：先双击 install.bat，再双击 start.bat。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
