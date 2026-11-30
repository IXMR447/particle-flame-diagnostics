# -*- coding: utf-8 -*-
"""参数契约：平台唯一的参数定义源。

前端表单、默认值、预设、以及 engine/run_job.py 的取值都从这里派生，
新增一个参数只需要在这里加一行。
"""

RESOURCES = [
    {"key": "weights_flame", "label": "火焰分割权重", "kind": "flame",
     "hint": "flame_seg_new_best.pt —— 专用火焰模型，与颗粒模型分开选择"},
    {
        "key": "weights_yolo",
        "label": "YOLO-seg 权重",
        "kind": "yolo",
        "hint": "best.pt —— 颗粒实例分割模型",
    },
    {
        "key": "weights_sam",
        "label": "SAM 权重",
        "kind": "sam",
        "hint": "sam_vit_b_01ec64.pth —— 边界精修模型",
    },
]

# kind: int / float / bool / text / choice
# 每组给一段说明，前端直接展示，避免"这个参数干什么用"要翻文档。
GROUPS = [
    {"id": "flame_yolo", "title": "火焰分割与追踪", "desc": "专用 YOLO 分割模型 + ByteTrack。火焰 F ID 独立于颗粒 P ID，不自动声称粒火对应。",
     "params": [
         {"key": "flame_backend", "label": "火焰分析方法", "kind": "choice", "default": "yolo", "choices": ["yolo"], "help": "使用提供的监督学习模型，不依赖 SAM 或旧版亮度/光流规则。"},
         {"key": "flame_conf", "label": "火焰置信度阈值", "kind": "float", "default": .25, "min": .01, "max": .99, "step": .01},
         {"key": "flame_iou", "label": "重复框抑制阈值", "kind": "float", "default": .3, "min": .01, "max": .99, "step": .01},
         {"key": "flame_imgsz", "label": "火焰推理尺寸", "kind": "int", "default": 640, "min": 320, "max": 2048, "step": 32, "unit": "px"},
     ]},
    {
        "id": "micro", "title": "微爆候选筛查", "desc": "母颗粒消失后，预测位置附近集中出现多个持续可见的小颗粒。输出候选和证据，需回看确认。",
        "params": [
            {"key": "micro_enabled", "label": "启用微爆候选检测", "kind": "bool", "default": True},
            {"key": "micro_window", "label": "新颗粒出现时间窗", "kind": "int", "default": 3, "min": 1, "max": 20, "step": 1, "unit": "帧"},
            {"key": "micro_radius", "label": "最小搜索半径", "kind": "float", "default": 40, "min": 1, "max": 2000, "step": 1, "unit": "px", "help": "实际半径取该值与母颗粒等效直径的 1.5 倍中的较大值，适配不同分辨率。"},
            {"key": "micro_min_children", "label": "最少新颗粒数", "kind": "int", "default": 3, "min": 2, "max": 100, "step": 1},
            {"key": "micro_min_points", "label": "母/子轨迹最少真实点", "kind": "int", "default": 2, "min": 1, "max": 20, "step": 1},
        ],
    },
    {
        "id": "run",
        "title": "数据与运行",
        "desc": "输入序列、时间基准与空间标定。标定填好后所有结果会同时给出物理单位。",
        "params": [
            {"key": "limit", "label": "只处理前 N 帧", "kind": "int", "default": 0,
             "min": 0, "max": 100000, "step": 1, "unit": "帧",
             "help": "0 表示全部。演示时建议 20–40 帧，现场跑得快。"},
            {"key": "fps", "label": "采集帧率", "kind": "float", "default": 30.0,
             "min": 0.1, "max": 1000000, "step": 1, "unit": "fps",
             "help": "决定 px/帧 ↔ px/s 的换算和视频播放速度。高速相机数据通常是 3000。"},
            {"key": "pixel_size_um", "label": "像素尺寸", "kind": "float", "default": 0.0,
             "min": 0, "max": 10000, "step": 0.01, "unit": "µm/px",
             "help": "一个像素对应的实际长度。填 0 表示未标定，结果保持纯像素单位。"},
            {"key": "capture_fps", "label": "耦合分析帧率", "kind": "float", "default": 0.0,
             "min": 0, "max": 1000000, "step": 1, "unit": "fps",
             "help": "模块三把 px/帧 换算成 mm/s 用。0 表示沿用上面的采集帧率。"},
            {"key": "mm_per_px", "label": "耦合分析像素尺寸", "kind": "float", "default": 0.0,
             "min": 0, "max": 100, "step": 0.0001, "unit": "mm/px",
             "help": "0 表示由上面的 µm/px 自动换算（÷1000）。"},
        ],
    },
    {
        "id": "model1",
        "title": "颗粒检测（感知层）",
        "desc": "YOLO-seg 输出实例多边形，是整条链路的第一道证据。",
        "params": [
            {"key": "target_class", "label": "目标类别", "kind": "text", "default": "",
             "help": "模型里的类别名，逗号分隔可写多个；留空表示不过滤（导出全部类别）。"},
            {"key": "conf", "label": "置信度阈值", "kind": "float", "default": 0.2,
             "min": 0.01, "max": 0.99, "step": 0.01,
             "help": "调低召回更多弱目标，但光晕和噪点也会进来。"},
            {"key": "imgsz", "label": "推理尺寸", "kind": "int", "default": 1280,
             "min": 320, "max": 2048, "step": 32, "unit": "px",
             "help": "YOLO 输入缩放尺寸。图像本身只有 384×512，1280 已足够。"},
            {"key": "device", "label": "推理设备", "kind": "choice", "default": "auto",
             "choices": ["auto", "cpu", "0"], "help": "auto 交给 ultralytics 决定；CPU 上也能跑。"},
        ],
    },
    {
        "id": "track",
        "title": "跨帧跟踪（测量层）",
        "desc": "以预测中心距离、面积比、掩膜平均颜色差和相邻帧掩膜 IoU 构成综合代价，进行唯一身份关联与断帧重连。当前颗粒流程为自定义运动关联，未使用改进 ByteTrack。",
        "params": [
            {"key": "tracker", "label": "跟踪器", "kind": "choice", "default": "nearest",
             "choices": ["nearest", "none"],
             "help": "nearest = 项目自研的多线索运动关联（推荐）；none = 每帧独立编号。"},
            {"key": "max_track_distance", "label": "最大关联距离", "kind": "float", "default": 100,
             "min": 1, "max": 2000, "step": 1, "unit": "px",
             "help": "相邻帧质心距离超过此值不再视为同一颗粒。"},
            {"key": "max_track_gap", "label": "允许断帧", "kind": "int", "default": 3,
             "min": 0, "max": 30, "step": 1, "unit": "帧",
             "help": "中间漏检几帧仍尝试接回同一条轨迹。"},
            {"key": "max_gap_link_distance", "label": "断帧重连距离", "kind": "float", "default": 160,
             "min": 1, "max": 4000, "step": 1, "unit": "px",
             "help": "跨断帧拼接时，预测位置与新轨迹起点的最大允许距离。"},
            {"key": "max_size_ratio", "label": "面积比上限", "kind": "float", "default": 3.0,
             "min": 1.01, "max": 20, "step": 0.1,
             "help": "两帧颗粒面积比超过此值即判定不是同一颗。越小越严。"},
            {"key": "max_color_distance", "label": "颜色距离上限", "kind": "float", "default": 70,
             "min": 0, "max": 441, "step": 1, "unit": "BGR L2",
             "help": "掩码平均颜色差超过此值直接排除。0 表示不启用颜色判据。"},
            {"key": "suppress_overlap", "label": "同帧去重", "kind": "bool", "default": True,
             "help": "去掉同一帧里重叠的重复掩码和亮颗粒光晕。"},
            {"key": "suppress_iou", "label": "去重 IoU 阈值", "kind": "float", "default": 0.2,
             "min": 0, "max": 1, "step": 0.01},
            {"key": "suppress_center_ratio", "label": "去重中心距系数", "kind": "float", "default": 1.0,
             "min": 0, "max": 5, "step": 0.1,
             "help": "中心距小于该系数 × 较大直径，判为光晕/重复。"},
            {"key": "interpolate_missing", "label": "补缺失帧", "kind": "bool", "default": True,
             "help": "轨迹内部缺失帧线性插值，并用 interpolated=true 标记，不冒充真实检测。"},
            {"key": "fit_tracks", "label": "轨迹多项式拟合", "kind": "bool", "default": True},
            {"key": "track_fit_degree", "label": "拟合阶数", "kind": "int", "default": 2,
             "min": 1, "max": 4, "step": 1},
            {"key": "use_fitted_for_speed", "label": "速度用拟合坐标", "kind": "bool", "default": True,
             "help": "开启后速度更平滑；关闭则用原始/插值坐标，噪声更大但更接近实测。"},
            {"key": "min_track_real_points", "label": "合格轨迹最少真实点", "kind": "int", "default": 3,
             "min": 1, "max": 100, "step": 1},
        ],
    },
    {
        "id": "output1",
        "title": "可视化输出",
        "desc": "默认将逐帧模型结果自动生成一段可网页播放的总览视频，包含颗粒轮廓、轨迹和ID；有火焰结果时同步叠加。",
        "params": [
            {"key": "save_track_videos", "label": "额外生成逐颗粒短片", "kind": "bool", "default": False},
            {"key": "save_full_video", "label": "自动生成结果总览视频", "kind": "bool", "default": True},
            {"key": "video_slowdown", "label": "视频慢放倍数", "kind": "float", "default": 5,
             "min": 1, "max": 100, "step": 1},
        ],
    },
    {
        "id": "sam",
        "title": "SAM 精修",
        "desc": "SAM 只做局部边界精修，不负责全图发现。CPU 上偶发原生崩溃，长序列建议限流线程。",
        "params": [
            {"key": "sam_model_type", "label": "SAM 模型类型", "kind": "choice", "default": "vit_b",
             "choices": ["vit_b", "vit_l", "vit_h"],
             "help": "必须与权重文件匹配：sam_vit_b_01ec64.pth → vit_b，否则加载报错。"},
            {"key": "sam_device", "label": "SAM 设备", "kind": "choice", "default": "cpu",
             "choices": ["cpu", "cuda"], "help": "原代码把 device 写死为 cpu，这里放开了。"},
            {"key": "sam_min_area", "label": "最小区域面积", "kind": "int", "default": 50,
             "min": 1, "max": 10000, "step": 1, "unit": "px²"},
            {"key": "alpha", "label": "掩膜叠加透明度", "kind": "float", "default": 0.45,
             "min": 0, "max": 1, "step": 0.05},
            {"key": "use_flame_sam", "label": "启用火焰 SAM 精修", "kind": "bool", "default": True,
             "help": "关闭即为消融 A：只用物理候选，不看 SAM。"},
            {"key": "use_temporal", "label": "启用时序约束", "kind": "bool", "default": True,
             "help": "光流传播 + 扩张限幅。关闭后每帧独立，可用来对比时序带来的稳定性。"},
            {"key": "save_diag", "label": "保存诊断拼图", "kind": "bool", "default": True,
             "help": "每帧 8 联图（原图/灰度/候选/最终），文件较多。"},
        ],
    },
    {
        "id": "flame",
        "title": "火焰候选判据（核心）",
        "desc": "把燃烧物理知识写成可计算判据：亮边、闭合、邻近、尺度。组2 的假火焰主要在这里治理。",
        "params": [
            {"key": "gray_min", "label": "灰度下限", "kind": "int", "default": 8,
             "min": 0, "max": 255, "step": 1},
            {"key": "rim_kernel", "label": "top-hat 核尺寸", "kind": "int", "default": 31,
             "min": 3, "max": 151, "step": 2, "unit": "px",
             "help": "检测亮边前锋的结构元素尺寸，应略大于火焰亮边厚度。"},
            {"key": "rim_thresh", "label": "亮边阈值", "kind": "int", "default": 15,
             "min": 0, "max": 255, "step": 1},
            {"key": "close_kernel", "label": "闭运算核", "kind": "int", "default": 9,
             "min": 1, "max": 51, "step": 2},
            {"key": "close_iter", "label": "闭运算次数", "kind": "int", "default": 2,
             "min": 0, "max": 10, "step": 1},
            {"key": "min_region_area", "label": "候选最小面积", "kind": "int", "default": 100,
             "min": 1, "max": 100000, "step": 1, "unit": "px²"},
            {"key": "max_aspect", "label": "候选最大长宽比", "kind": "float", "default": 3.0,
             "min": 1, "max": 100, "step": 0.1},
            {"key": "min_circularity", "label": "候选最小圆度", "kind": "float", "default": 0.1,
             "min": 0, "max": 1, "step": 0.01},
            {"key": "min_closure_score", "label": "基础闭合度门限", "kind": "float", "default": 0.55,
             "min": 0, "max": 1, "step": 0.01,
             "help": "24 个方向上有多少方向能打到亮边。贴颗粒时用这个值。"},
            {"key": "far_closure_penalty", "label": "远处闭合度惩罚", "kind": "float", "default": 0.3,
             "min": 0, "max": 1, "step": 0.01,
             "help": "离颗粒越远，要求的闭合度越高。抑制空白亮区是主要手段之一。"},
            {"key": "closure_n_angles", "label": "闭合度采样方向数", "kind": "int", "default": 24,
             "min": 4, "max": 72, "step": 4},
            {"key": "particle_search_k", "label": "颗粒邻近搜索系数", "kind": "float", "default": 1.5,
             "min": 0, "max": 10, "step": 0.1,
             "help": "搜索半径 = k × 颗粒等效半径。0 表示退回到固定 assign_dist。"},
            {"key": "assign_dist", "label": "颗粒-火焰分配距离", "kind": "float", "default": 60,
             "min": 0, "max": 1000, "step": 1, "unit": "px"},
            {"key": "detach_dist", "label": "脱离判定距离", "kind": "float", "default": 45,
             "min": 0, "max": 1000, "step": 1, "unit": "px",
             "help": "离主体液滴小于此值的颗粒视为尚未脱离，不参与火焰归属。"},
            {"key": "solid_dist", "label": "主体火焰干扰距离", "kind": "float", "default": 45,
             "min": 0, "max": 1000, "step": 1, "unit": "px"},
            {"key": "flame_dist_margin", "label": "SAM 扩展距离倍率", "kind": "float", "default": 1.5,
             "min": 1, "max": 5, "step": 0.05,
             "help": "技术说明书点名的假火焰风险点。收紧到 1.2 左右可以先看组2 的变化。"},
            {"key": "sam_refine_margin", "label": "SAM 扩展像素", "kind": "int", "default": 5,
             "min": 0, "max": 100, "step": 1, "unit": "px"},
            {"key": "left_margin", "label": "左边界外扩", "kind": "int", "default": 20,
             "min": 0, "max": 500, "step": 1, "unit": "px"},
            {"key": "right_margin", "label": "右边界外扩", "kind": "int", "default": 30,
             "min": 0, "max": 500, "step": 1, "unit": "px"},
            {"key": "up_margin", "label": "上边界外扩", "kind": "int", "default": 20,
             "min": 0, "max": 500, "step": 1, "unit": "px"},
            {"key": "particle_present_dist", "label": "在场判定距离", "kind": "float", "default": 60,
             "min": 0, "max": 1000, "step": 1, "unit": "px"},
        ],
    },
    {
        "id": "flow",
        "title": "光流与时序",
        "desc": "前帧掩膜随图像运动推进，并用历史扩张速度限幅，抑制单帧漂移。",
        "params": [
            {"key": "flow_scale", "label": "光流计算降采样", "kind": "float", "default": 0.5,
             "min": 0.1, "max": 1, "step": 0.05},
            {"key": "flow_mag_thresh", "label": "光流幅值阈值", "kind": "float", "default": 2.0,
             "min": 0, "max": 100, "step": 0.1, "unit": "px"},
            {"key": "flow_validate_thresh", "label": "运动验证阈值", "kind": "float", "default": 2.0,
             "min": 0, "max": 100, "step": 0.1, "unit": "px"},
            {"key": "min_moving_ratio", "label": "最少运动像素占比", "kind": "float", "default": 0.05,
             "min": 0, "max": 1, "step": 0.01,
             "help": "候选亮边上运动像素比例低于此值，判为静止亮带并丢弃。治理假火焰的关键参数。"},
            {"key": "flow_boundary_thresh", "label": "边界运动阈值", "kind": "float", "default": 1.0,
             "min": 0, "max": 100, "step": 0.1},
            {"key": "temporal_max_gap", "label": "最大连续继承帧", "kind": "int", "default": 5,
             "min": 0, "max": 50, "step": 1, "unit": "帧",
             "help": "完全无新证据时，最多向前继承前帧火焰几帧。太小会断，太大会拖长错误。"},
        ],
    },
    {
        "id": "preprocess",
        "title": "平场预处理",
        "desc": "扣除静态亮度梯度。图片1 这类有明显上下渐变的序列需要开启。",
        "params": [
            {"key": "flat_field", "label": "启用平场校正", "kind": "bool", "default": False},
            {"key": "bg_percentile", "label": "背景估计分位数", "kind": "int", "default": 50,
             "min": 0, "max": 100, "step": 1,
             "help": "50 = 时间中位数。数值越低，背景估计越接近暗场。"},
            {"key": "flatten_gain", "label": "平场后对比度增益", "kind": "float", "default": 3.0,
             "min": 1, "max": 10, "step": 0.1},
        ],
    },
    {
        "id": "coupling",
        "title": "耦合分析（分析层）",
        "desc": "模块三从空间、尺度、动态、统计四个层面描述两相耦合，并给出逐帧状态。",
        "params": [
            {"key": "track_dist", "label": "火焰跨帧关联距离", "kind": "float", "default": 50,
             "min": 1, "max": 2000, "step": 1, "unit": "px"},
            {"key": "coupling_min_area", "label": "忽略最小连通域", "kind": "int", "default": 50,
             "min": 0, "max": 100000, "step": 1, "unit": "px²"},
            {"key": "particle_track_dist", "label": "颗粒跨帧匹配距离", "kind": "float", "default": 100,
             "min": 1, "max": 2000, "step": 1, "unit": "px"},
            {"key": "video_fps", "label": "结果视频帧率", "kind": "float", "default": 5,
             "min": 1, "max": 120, "step": 1, "unit": "fps"},
        ],
    },
]

PRESETS = {
    "均衡": {},
    "保守": {
        "conf": 0.35, "max_size_ratio": 2.0, "min_closure_score": 0.7,
        "min_moving_ratio": 0.1, "flame_dist_margin": 1.2, "min_region_area": 300,
    },
    "激进": {
        "conf": 0.15, "max_size_ratio": 4.0, "min_closure_score": 0.45,
        "min_moving_ratio": 0.02, "flame_dist_margin": 1.8, "min_region_area": 60,
    },
}

STAGES = {
    "1": {"title": "01 · 颗粒追踪", "module": "01_颗粒检测与追踪"},
    "2": {"title": "02 · 火焰分割", "module": "YOLO-seg + ByteTrack"},
    "3": {"title": "历史耦合分析（未启用）", "module": "03_耦合分析"},
}


def _flat_params():
    flat = {}
    for group in GROUPS:
        for param in group["params"]:
            flat[param["key"]] = param
    return flat


PARAMS_BY_KEY = _flat_params()


def defaults():
    values = {key: param["default"] for key, param in PARAMS_BY_KEY.items()}
    values["weights_yolo"] = ""
    values["weights_sam"] = ""
    values["weights_flame"] = ""
    return values


def coerce(values):
    """把前端传来的字符串统一转成声明的类型，并做范围夹取。"""
    out = defaults()
    for key, param in PARAMS_BY_KEY.items():
        if key not in values:
            continue
        raw = values[key]
        kind = param["kind"]
        try:
            if kind == "int":
                out[key] = int(float(raw))
            elif kind == "float":
                out[key] = float(raw)
            elif kind == "bool":
                out[key] = raw if isinstance(raw, bool) else str(raw).lower() in ("1", "true", "on", "yes")
            elif kind == "choice":
                out[key] = str(raw) if str(raw) in param["choices"] else param["default"]
            else:
                out[key] = str(raw)
        except (TypeError, ValueError):
            out[key] = param["default"]
        if kind in ("int", "float") and param.get("min") is not None:
            out[key] = max(param["min"], min(param.get("max", out[key]), out[key]))
    for key in ("weights_yolo", "weights_sam", "weights_flame"):
        if key in values:
            out[key] = str(values[key] or "")
    return out


def dump():
    return {
        "groups": GROUPS,
        "resources": RESOURCES,
        "presets": PRESETS,
        "stages": STAGES,
        "defaults": defaults(),
    }
