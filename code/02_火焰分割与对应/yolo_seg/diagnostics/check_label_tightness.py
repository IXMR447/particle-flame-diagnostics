r"""检查已标注帧：多边形下边界是否明显早于图像里实际能看到的亮度延伸。

对每个标注多边形，沿其下边界往下探一段距离，看灰度值衰减曲线——
如果标注下边界处亮度还很高（没到背景水平），说明标注本身就画短了。

用法:
    python check_label_tightness.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

SRC = Path(r"D:\AI\新增数据_frames")


def main():
    for jf in sorted(SRC.glob("*.json")):
        meta = json.loads(jf.read_text(encoding="utf-8"))
        shapes = [s for s in meta["shapes"] if s.get("shape_type") == "polygon"]
        if not shapes:
            continue
        img_path = SRC / meta["imagePath"]
        buf = np.fromfile(str(img_path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        h, w = img.shape

        for sh in shapes:
            pts = np.array(sh["points"], dtype=np.float32)
            y_max = pts[:, 1].max()
            # 找到下边界附近(y_max 上下 5px)的那几个点, 取它们的 x 范围
            near = pts[np.abs(pts[:, 1] - y_max) < 8]
            x0, x1 = int(near[:, 0].min()), int(near[:, 0].max())
            x0, x1 = max(0, x0 - 5), min(w, x1 + 5)
            y0 = int(y_max)

            # 沿下边界往下 40px，每 5px 取一行在 [x0,x1] 范围内的平均灰度
            profile = []
            for dy in range(0, 41, 5):
                y = min(h - 1, y0 + dy)
                row = img[y, x0:x1]
                profile.append(int(row.mean()) if row.size else -1)

            print(f"{jf.stem}  多边形下边界 y={y0}  "
                  f"往下40px灰度曲线: {profile}")


if __name__ == "__main__":
    main()
