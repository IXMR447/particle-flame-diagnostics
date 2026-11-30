import cv2
import numpy as np


def remove_small_regions(mask, min_area):
    mask_u8 = mask.astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, 8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            mask_u8[labels == i] = 0
    return mask_u8


def centroid_of(mask):
    coords = np.argwhere(mask > 0)
    if len(coords) == 0:
        return None
    return float(coords[:, 1].mean()), float(coords[:, 0].mean())


def box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def merge_boxes(boxes, iou_thresh=0.5):
    n = len(boxes)
    if n <= 1:
        return list(boxes)

    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(n):
        for j in range(i + 1, n):
            if box_iou(boxes[i], boxes[j]) > iou_thresh:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    merged = []
    for group in groups.values():
        merged.append((
            min(boxes[k][0] for k in group),
            min(boxes[k][1] for k in group),
            max(boxes[k][2] for k in group),
            max(boxes[k][3] for k in group),
        ))
    return merged


def connected_regions(mask, min_area):
    regions = []
    if not mask.any():
        return regions
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        regions.append(((labels == i).astype(np.uint8), (float(centroids[i][0]), float(centroids[i][1]))))
    return regions

