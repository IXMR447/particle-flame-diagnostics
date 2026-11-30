from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectConfig:
    image_dir: str = "data"
    output_dir: str = "output"
    sam_checkpoint: str = "weights/sam_vit_b_01ec64.pth"
    sam_model_type: str = "vit_b"
    device: str = "cpu"
    flatten_datasets: tuple = ("图片1",)
    # 上一个项目（YOLO-seg + 跟踪）输出的颗粒 mask 与稳定 ID，见 masks.json
    upstream_masks_json: str = ""


@dataclass(frozen=True)
class SegmentationConfig:
    min_area: int = 50
    alpha: float = 0.45
    # 上一个项目输出的类别名（YOLO-seg），映射到 splash/main 角色
    upstream_splash_class: str = "飞溅液滴"
    upstream_main_class: str = "主体液滴"


@dataclass(frozen=True)
class FlameConfig:
    gray_min: int = 8
    rim_kernel: int = 31
    rim_thresh: int = 15
    left_margin: int = 20
    right_margin: int = 30
    up_margin: int = 20
    flow_mag_thresh: float = 2.0
    flow_scale: float = 0.5
    track_dist: float = 50.0
    detach_dist: float = 45.0
    solid_dist: float = 45.0
    assign_dist: float = 60.0
    particle_present_dist: float = 60.0
    n_gray_levels: int = 4
    bg_percentile: int = 50
    # 平场后的对比度增益（放大暗信号，便于分割）
    flatten_gain: float = 3.0
    # 火焰边界运动阈值：光流幅值高于此值才算火焰前锋（静止白边被剔除）
    flow_boundary_thresh: float = 1.0
    # 闭合亮边区域检测
    close_kernel: int = 9
    close_iter: int = 2
    min_region_area: int = 100
    max_aspect: float = 3.0
    min_circularity: float = 0.1
    min_closure_score: float = 0.55
    # 远离颗粒时闭合度阈值的额外增量（越远要求闭合越强，抑制空白区域误判）
    far_closure_penalty: float = 0.3
    closure_n_angles: int = 24
    # 颗粒邻近（自适应）：search_radius = k * sqrt(area/pi)，fallback 用 assign_dist
    particle_search_k: float = 1.5
    # 光流作为「验证」而非「发现」：候选区域内有运动的像素占比
    flow_validate_thresh: float = 2.0
    min_moving_ratio: float = 0.05
    # SAM 精修时允许扩展的最大像素（防止 SAM 跑到候选区域之外的环境）
    sam_refine_margin: int = 5
    # 火焰离颗粒的最大距离系数：max_dist = 候选自身最远距离 × 此系数。
    # 半圆形颗粒火焰薄、候选近，上限自动小；拖尾颗粒候选远，上限自动大。
    flame_dist_margin: float = 1.5
    # 时序前向继承：当前帧既无候选也无火焰时，最多向前继承前帧火焰的连续帧数。
    # 超过该值仍无新证据则停止继承，避免火焰被无限拖长。
    temporal_max_gap: int = 5


PROJECT = ProjectConfig()
SEGMENTATION = SegmentationConfig()
FLAME = FlameConfig()

