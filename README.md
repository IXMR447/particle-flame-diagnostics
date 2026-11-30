# 颗粒与火焰智能诊断平台

面向实验图像序列的本地网页分析平台：颗粒分割与跨帧追踪、微爆候选筛查、专用火焰分割与追踪、结果视频合并，以及 DeepSeek 辅助证据分析。

## 安装与运行

1. Windows 安装 Python 3.10 以上，建议 3.11。
2. 首次运行 `install.bat` 安装依赖，需要联网。
3. 将颗粒模型 `best20.pt`、火焰模型 `flame_seg_new_best.pt` 放入 `platform/models/`。
4. 运行 `start.bat`，浏览器打开 http://127.0.0.1:8765 。
5. 在网页导入实验图像序列并创建工作空间，选择对应模型运行分析。

本仓库保存源码、测试、启动脚本与说明，不包含模型、实验数据、历史结果、虚拟环境或 API 密钥。两个模型和示例见单独交接的轻量压缩包；模型文件名无需改为 best.pt。

当前颗粒追踪和专用火焰流程不依赖 SAM；旧版 SAM 路径需要另行提供对应权重。历史文档中涉及旧版全流程的操作，以本 README 为准。

DeepSeek 辅助分析需在网页配置自己的 API Key；不配置仍可运行本地模型功能。密钥按 Windows 当前账户加密保存，不应提交到 GitHub。

## 证据边界

- 颗粒追踪使用位置、面积、颜色、IoU 等多线索关联。ID 消失后出现多个新 ID 只构成微爆候选，需逐帧核验。
- 专用火焰模型使用 YOLO 实例分割与 ByteTrack；火焰 F ID 和颗粒 P ID 独立，未验证一一对应或耦合因果关系。
- 交接包中的31张火焰图为不连续、参与过训练的标注抽样，只用于流程演示，不能作为独立准确率测试。
- 动力学分析需确认实验帧率和空间标定，视频播放速度不代表实验时间。
- AI 报告区分测量事实、支持证据、替代解释和数据限制，辅助核查，不自动确证物理机理。

## 开发与检查

`platform/web/` 网页；`platform/engine/` 分析和视频处理；`platform/server.py` 本地接口；`code/` 原始算法；`platform/deepseek_client.py` AI 接口与提示词。

```powershell
python -m unittest discover -s platform -p "test_*.py"
node --test platform/test_report_format.cjs
```

Node 仅用于前端格式测试，不是运行必需依赖。
`platform/pack_handoff.py` 依赖完整工作目录中未提交的两组示例数据，单独克隆源码无法直接重建交接包。
更多方法和限制见《颗粒微爆分析说明.md》《新火焰模型接入说明.md》《海报与网站功能核对.md》。
