import os

import cv2
import numpy as np

from .io_utils import imread_unicode
from .mask_utils import remove_small_regions


def segment_gray_kmeans(gray, n_levels=4):
    data = gray.reshape(-1, 1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, n_levels, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel().astype(np.int64)
    centers = centers.ravel()
    order = np.argsort(centers)
    remap = {int(old): int(new) for new, old in enumerate(order)}
    labels = np.array([remap[int(label)] for label in labels], dtype=np.uint8).reshape(gray.shape)
    return labels, centers[order]


def compute_flow(prev_gray, gray, scale=0.5):
    if scale < 1.0:
        prev = cv2.resize(prev_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        curr = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    else:
        prev, curr = prev_gray, gray
    flow = cv2.calcOpticalFlowFarneback(prev, curr, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    if scale < 1.0:
        flow = cv2.resize(flow, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] /= scale
        flow[..., 1] /= scale
    return flow


def segment_flame_rim(gray, kernel_size, thresh):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    rim = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    return (rim > thresh).astype(np.uint8)


def estimate_background(images, image_dir, step=1, percentile=50):
    frames = []
    for filename in images[::step]:
        gray = imread_unicode(os.path.join(image_dir, filename), cv2.IMREAD_GRAYSCALE)
        if gray is not None:
            frames.append(gray.astype(np.float32))
    if not frames:
        return None
    stack = np.stack(frames)
    if percentile == 50:
        return np.median(stack, axis=0)
    return np.percentile(stack, percentile, axis=0)


def load_gt_masks(gt_dir, h, w):
    masks = {}
    if not os.path.isdir(gt_dir):
        return masks
    for filename in os.listdir(gt_dir):
        if not filename.lower().endswith("_mask.png"):
            continue
        mask = imread_unicode(os.path.join(gt_dir, filename), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape[:2] == (h, w):
            masks[filename[:-len("_mask.png")]] = mask > 0
    return masks


def sam_segment_box(predictor, box, width, height, min_area, mask_input=None):
    x1 = int(max(0, box[0]))
    y1 = int(max(0, box[1]))
    x2 = int(min(width, box[2]))
    y2 = int(min(height, box[3]))
    if x2 <= x1 or y2 <= y1:
        return None
    kwargs = {
        "box": np.array([[x1, y1, x2, y2]], dtype=float),
        "multimask_output": False,
    }
    if mask_input is not None:
        kwargs["mask_input"] = mask_input
    masks, _, _ = predictor.predict(**kwargs)
    return remove_small_regions(masks[0], min_area)
