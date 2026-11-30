<p align="center">
  <img src="docs/assets/yanxi-logo.svg" alt="焰析 Logo" width="320">
</p>

<h1 align="center">焰析 · 颗粒与火焰智能诊断平台</h1>

<p align="center">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <img src="https://img.shields.io/badge/Platform-Windows-0078D4" alt="运行平台 Windows">
  <a href="https://github.com/ultralytics/ultralytics"><img src="https://img.shields.io/badge/Vision-YOLO-111F68" alt="视觉模型 YOLO"></a>
  <a href="https://www.deepseek.com/"><img src="https://img.shields.io/badge/AI-DeepSeek-4D6BFE" alt="AI DeepSeek"></a>
  <img src="https://img.shields.io/badge/Deployment-Local-287D5A" alt="本地部署">
</p>

面向燃烧实验图像序列的本地网页分析工具，集成颗粒追踪、微爆候选筛查、火焰分割和 AI 证据解读。

[快速开始](#快速开始) · [模型与数据](#模型与数据) · [开发与测试](#开发与测试) · [文档](#文档)

## 主要功能

流程编号统一为 **01 颗粒追踪 → 02 火焰分割 → 03 证据分析 → 04 人工核验**。导入为准备工作，结果与视频是分析产物；每次自动运行另有独立任务 ID，03/04 不计入视觉模型执行进度。

| 功能 | 输出 |
| --- | --- |
| 颗粒检测与追踪 | 实例轮廓、颗粒 ID、轨迹与测量数据 |
| 微爆候选筛查 | 母颗粒消失与邻近新颗粒的时空关联证据 |
| 火焰分割与追踪 | 火焰轮廓、独立 F ID、逐帧面积 |
| 结果回看 | 叠加视频、CSV、关键帧与人工核验记录 |
| DeepSeek 辅助分析 | 分节报告、支持证据、替代解释与核验建议 |

技术栈：Python、Ultralytics/PyTorch、OpenCV、原生 HTML/CSS/JavaScript。当前主要面向 Windows 本地运行，支持 CPU，CUDA 可选。

## 快速开始

准备 Python 3.10+（建议 3.11）、Git，以及首次安装所需的网络连接。

```powershell
git clone https://github.com/IXMR447/particle-flame-diagnostics.git
cd particle-flame-diagnostics
.\install.bat
```

将下表中的两个模型放入 `platform/models/`，再启动：

```powershell
.\start.bat
```

打开 [本地网页](http://127.0.0.1:8765)，导入图像序列 ZIP → 创建工作空间 → 颗粒追踪 → 火焰分割 → 查看数据与视频。火焰入口会先重新执行颗粒追踪，再执行火焰分割，两个流程都可选择同一工作空间。支持 BMP、PNG、JPG/JPEG、TIF/TIFF；请保留原始帧号与顺序。

私有仓库需先获得访问权限。端口在 `platform/config.json` 配置，关闭启动窗口即停止服务。

## 模型与数据

| 文件 | 用途 | 获取方式 |
| --- | --- | --- |
| `best20.pt` | 颗粒实例分割 | 项目负责人提供的轻量交接包 |
| `flame_seg_new_best.pt` | 专用火焰实例分割 | 同上 |

仓库仅包含源码和文档；模型、数据、历史结果与密钥不入库。交接包另含42张颗粒示例和31张火焰抽样图。当前两条专用流程不需要 SAM，旧版 SAM 路径需另备权重。

DeepSeek 为可选功能：在网页配置自己的 API Key 后使用；未配置不影响本地检测、追踪和视频生成。密钥按 Windows 当前账户加密保存。

## 使用限制

- 微爆输出为候选，ID 消失与新 ID 集中出现仍需人工核验，AI 报告不代替物理确证。
- 颗粒 P ID 与火焰 F ID 独立，尚未验证一一对应或耦合因果关系。
- 31张火焰示例可提取颗粒特征和火焰轮廓，缺帧处重置追踪，停用微爆及时间速度推断。该抽样不连续且参与过训练，仅演示流程；独立评估需新增测试数据，连续追踪需完整原始帧。
- 定量动力学需确认采集帧率与空间标定；结果视频播放速度不代表实验时间。

## 开发与测试

```text
platform/
├── server.py           本地接口
├── web/                网页与报告排版
├── engine/             分析与视频处理
├── deepseek_client.py  AI 接口与提示词
└── test_*              自动化测试
code/                   原始算法模块
```

安装依赖后运行：

```powershell
python -m unittest discover -s platform -p "test_*.py"
node --test platform/test_report_format.cjs
```

Node 仅用于前端格式测试。`platform/pack_handoff.py` 用于从完整工作目录构建交接包，依赖未入库的示例数据。

## 文档

- [颗粒与微爆分析](颗粒微爆分析说明.md)
- [火焰模型接入及数据限制](新火焰模型接入说明.md)
- [结果视频说明](结果视频说明.md)
- [网站与海报功能核对](海报与网站功能核对.md)

历史说明与当前入口不一致时，以本 README 为准。启动失败先看终端日志；模型或结果问题可在 [Issues](https://github.com/IXMR447/particle-flame-diagnostics/issues) 提交复现步骤、环境和脱敏日志，代码修改通过 PR 提交。

## 许可与致谢

项目尚未声明统一的根目录许可证；颗粒模块附有 [MIT 许可](code/01_颗粒检测与追踪/LICENSE.md)，不代表全部代码和模型均适用 MIT。依赖及素材遵循各自许可，图标与品牌来源见 [素材说明](platform/web/icons/ASSET-SOURCES.md) 和 [图标许可](platform/web/icons/LICENSE)。

感谢 [Ultralytics](https://github.com/ultralytics/ultralytics)、[PyTorch](https://github.com/pytorch/pytorch)、[OpenCV](https://github.com/opencv/opencv) 与 [DeepSeek](https://www.deepseek.com/)。
