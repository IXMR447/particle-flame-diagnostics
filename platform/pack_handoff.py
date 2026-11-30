"""Create a lightweight handoff ZIP without deleting or modifying source data."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parent.parent
SKIP = {"__pycache__", ".venv", ".secrets", "runs", "workspaces", "imports", ".git"}
SAMPLES = {
    "颗粒微爆示例": "20261128_112214_117038/input/raw_f561fd",
    "火焰抽样示例": "20261129_195014_8fc673/input/raw_799c6d",
}
README = """# 轻量交接包 · 2026-11-30

## 安装与启动
1. 使用 Windows、Python 3.10 以上（建议 3.11）。首次联网双击 install.bat，安装依赖。
2. 双击 start.bat，浏览器打开 http://127.0.0.1:8765 。保持终端窗口运行。
3. 两个示例工作空间会自动注册；重新解压或移动文件夹后仍通过 start.bat 启动。
4. 颗粒追踪选择 best20.pt；火焰分割选择 flame_seg_new_best.pt。两个权重已包含，无需另找 best.pt。
5. 新颗粒追踪与专用火焰流程不需要 SAM；旧版 SAM 路径未随包附带 SAM 权重。
6. DeepSeek API 密钥没有随包传递。接手者在网页重新配置自己的密钥，Flash 模型由接口配置选择；本地分析无需 API 密钥。

## 包含与省略
包含当前网页、后端、算法源码、测试、依赖清单、两个模型权重，以及42张颗粒微爆图像和31张火焰抽样图（保留标注与序列元数据）。
另附新火焰导入材料中的训练与转换脚本作为参考，脚本中的原机器路径需接手者按自己的训练数据修改。
省略图片1、图片2、组1～4、历史任务结果/视频、重复导入产物、临时文件、日志、缓存、虚拟环境和密钥。
这不是历史实验全量归档；首次打开没有旧任务、AI报告和人工审核历史，需运行示例重新生成结果。
文件清单.json 提供每个交接文件的大小与 SHA-256，可核对传输完整性。

## 数据与模型边界
推理使用已保存的 .pt 权重，移除旧原图不会改变这些权重，也不会使已训练模型“失忆”。
旧数据仍可能有复现实验、回归评估或再训练价值，因此原项目文件未删除，只从交接包排除；不要把本包当成训练数据备份。
42张颗粒图用于微爆候选筛查，ID消失并出现多个新ID不是微爆的物理确证，需要逐帧核验。
31张火焰图为不连续标注抽样，参与过训练；只用于流程演示，不代表独立准确率。不得把播放速度当实验采集帧率。
颗粒 P ID 与火焰 F ID 独立，当前不提供已经验证的一一对应或耦合因果结论。
连续火焰追踪验证仍需完整原始视频/全部原始帧；定量动力学需确认实验帧率和空间标定。

## 开发交接
platform/server.py：本地接口；platform/web：网页；platform/engine：分析与视频合并；code：原始算法模块。
platform/deepseek_client.py：证据分析及专业报告提示词；platform/web/report-format.js：安全报告排版。
platform/handoff_start.py：移动后自动更新内置示例路径，不包含原电脑绝对路径。
依赖安装通常明显大于压缩包，且首次安装需要联网；本包不是免安装离线可执行程序。
验证：python -m unittest discover -s platform -p "test_*.py"；node --test platform/test_report_format.cjs（Node只用于前端测试）。
"""


def build():
    files = {}

    def add_tree(source, destination):
        for path in sorted(source.rglob("*")):
            rel = path.relative_to(source)
            if path.is_file() and not (set(rel.parts) & SKIP) and path.suffix not in {".pyc", ".pyo", ".log"}:
                files[(Path(destination) / rel).as_posix()] = path

    add_tree(ROOT / "platform", "platform")
    add_tree(ROOT / "code", "code")
    for name, relative in SAMPLES.items():
        source = ROOT / "data/.workspace_data" / relative
        if not source.is_dir():
            raise FileNotFoundError(source)
        add_tree(source, "data/" + name)
    for source in sorted((ROOT / "platform/imports").glob("*/代码")):
        add_tree(source, "reference/火焰训练与转换脚本")
    for name in ("requirements-base.txt", "install.bat", "使用说明.md", "新火焰模型接入说明.md", "颗粒微爆分析说明.md", "结果视频说明.md", "海报与网站功能核对.md"):
        files[name] = ROOT / name
    files.pop("platform/models/放权重到这里.txt", None)
    # The older packer references an obsolete source layout; use this packer instead.
    files.pop("platform/pack.py", None)
    generated = {
        "交接说明.md": README,
        "快速开始.txt": "请先阅读《交接说明.md》。\n首次运行 install.bat，再运行 start.bat。\n网页地址 http://127.0.0.1:8765\n两个模型和两个示例数据集均已包含；API 密钥需重新配置。\n",
        "start.bat": '@echo off\nchcp 65001 >nul\ncd /d "%~dp0"\nif exist "platform\\.venv\\Scripts\\python.exe" (\n  platform\\.venv\\Scripts\\python.exe platform\\handoff_start.py\n) else (\n  python platform\\handoff_start.py\n)\npause\n',
        "platform/config.json": json.dumps({"code_root": "../code", "data_root": "../data", "python_exe": ".venv/Scripts/python.exe", "host": "127.0.0.1", "port": 8765}, ensure_ascii=False, indent=2),
    }
    prefix = "颗粒火焰诊断平台-轻量交接版"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    archive = dist / (prefix + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".zip")
    manifest = []
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=9) as bundle:
        for name in sorted(files.keys() | generated.keys()):
            content = generated[name].replace("\n", "\r\n").encode("utf-8") if name in generated else files[name].read_bytes()
            bundle.writestr(prefix + "/" + name, content)
            manifest.append({"path": name, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()})
        bundle.writestr(prefix + "/文件清单.json", json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"))
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("Archive CRC verification failed")
        assert not any("/.secrets/" in name or "/runs/" in name for name in bundle.namelist())
        for name in ("best20.pt", "flame_seg_new_best.pt"):
            assert prefix + "/platform/models/" + name in bundle.namelist()
    print(json.dumps({"archive": str(archive), "files": len(manifest) + 1, "compressed_mb": round(archive.stat().st_size / 1024**2, 2), "uncompressed_mb": round(sum(item["bytes"] for item in manifest) / 1024**2, 2)}, ensure_ascii=False))
    return archive


if __name__ == "__main__":
    build()
