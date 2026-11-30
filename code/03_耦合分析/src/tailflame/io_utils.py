# -*- coding: utf-8 -*-
"""cv2 不支持中文路径, 统一用 np.fromfile + imdecode 做 Unicode 安全读取。"""

import numpy as np
import cv2


def imread_gray_unicode(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def imread_unicode(path):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)
