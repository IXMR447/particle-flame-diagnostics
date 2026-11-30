# 监督学习火焰分割工具链（YOLO11n-seg + ByteTrack）

来源：数据包 `新数据_火焰分析.zip`（新增数据.mp4，1076×720，298 帧，显微高速摄影，只做火焰分割）。
原始包完整归档在 `platform/imports/flame_a0e4674d6982/`。

## 与旧版火焰流程的区别

| | 旧版（`src/combustion_vision`） | 本工具链 |
|---|---|---|
| 方法 | 灰度阈值找亮边 + 光流验证 + 闭合度/圆度打分，可选 SAM 精修 | 人工标注 31 帧，微调 YOLO11n-seg 直接学习火焰外观 |
| 参数 | 20 多个手调阈值/半径/惩罚系数 | 置信度、NMS IoU、推理尺寸 3 个 |
| 时序 | 自写的"前帧继承"，限制最多继承帧数 | 标准 ByteTrack |
| 颗粒对应 | 按距离把火焰绑定到颗粒 | 不做；火焰 F ID 与颗粒 P ID 无关 |

平台阶段 2 的 `flame_backend=yolo` 就是本流程（实现见 `platform/engine/flame_yolo.py`，
等价于 `gen_flames_yolo.py` + `track.py`，并额外输出逐实例 CSV 与叠加图）。

## 文件

| 文件 | 用途 |
|---|---|
| `json2yolo.py` | X-AnyLabeling 多边形标注 → YOLO-seg 数据集（末尾 20% 帧为验证集） |
| `train.py` | 训练；默认从 `platform/models/flame_seg_new_best.pt` 继续微调 |
| `gen_flames_yolo.py` | 用模型对整段序列批量生成 uint16 火焰标签图 |
| `track.py` | YOLO-seg + ByteTrack，输出带 ID 的可视化，用于目检 |
| `labels_to_gt.py` | 标注 → 平台评估页的 `gt/<帧名>_mask.png` 与 `split.json`（平台新增） |
| `diagnostics/` | 排查过程中的一次性脚本，路径写死为原作者机器（`D:\AI\...`），使用前需改顶部常量 |

## 补标注后的完整流程

```powershell
python json2yolo.py <标注目录> <数据集目录>
python train.py --data <数据集目录>\data.yaml
python gen_flames_yolo.py --model <新best.pt> --images <全部帧目录> --output <掩码目录>
python labels_to_gt.py <标注目录> <平台数据集目录>\gt      # 让评估页显示 IoU/Dice
```

新权重放到 `platform/models/` 后即可在平台"火焰分割权重"下拉框中选择。

## 已知限制（来自数据提供方）

1. 验证集只有 6 张（9 个实例），mask mAP50=0.564、mAP50-95=0.424，方差很大。
2. 000043 这类"纵向圆形亮斑串"会被误检，同时漏掉真实拖尾，尚未补标注。
3. 暗淡拖尾处 mask 偏短，根源是标注本身画短了（已在 000018 帧确认）。
4. 31 帧标注全部参与过训练或选模，评估页的 IoU/Dice 不是独立测试精度。
