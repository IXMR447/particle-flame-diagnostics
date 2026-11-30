import os

import cv2
import numpy as np


IMAGE_EXTS = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff")
SKIP_DATASET_DIRS = {"gt", "gt_solid", "__pycache__"}


def imread_unicode(path, flags=cv2.IMREAD_COLOR):
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if ok:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        buf.tofile(path)
    return ok


def list_images(image_dir, limit=None):
    images = sorted(f for f in os.listdir(image_dir) if f.lower().endswith(IMAGE_EXTS))
    return images[:limit] if limit else images


def has_images(path):
    if not os.path.isdir(path):
        return False
    return any(f.lower().endswith(IMAGE_EXTS) for f in os.listdir(path))


def dataset_label(image_dir, data_root="data"):
    image_dir_abs = os.path.abspath(image_dir)
    data_root_abs = os.path.abspath(data_root)
    if image_dir_abs == data_root_abs:
        return None
    return os.path.basename(os.path.normpath(image_dir))


def resolve_image_dir(data_root="data", dataset=None):
    if dataset:
        if os.path.isdir(dataset):
            image_dir = dataset
        else:
            image_dir = os.path.join(data_root, dataset)
        if not os.path.isdir(image_dir):
            raise FileNotFoundError(f"Dataset directory not found: {image_dir}")
        if not has_images(image_dir):
            raise FileNotFoundError(f"No images found in dataset directory: {image_dir}")
        return image_dir

    root_has_images = has_images(data_root)
    dataset_dirs = []
    if os.path.isdir(data_root):
        for name in sorted(os.listdir(data_root)):
            path = os.path.join(data_root, name)
            if not os.path.isdir(path) or name in SKIP_DATASET_DIRS:
                continue
            if has_images(path):
                dataset_dirs.append(name)

    if root_has_images and dataset_dirs:
        names = ", ".join(dataset_dirs)
        raise ValueError(
            f"Images exist directly under {data_root} and dataset folders also exist ({names}). "
            "Use --dataset <name> to choose one explicitly."
        )
    if root_has_images:
        return data_root
    if len(dataset_dirs) == 1:
        return os.path.join(data_root, dataset_dirs[0])
    if len(dataset_dirs) > 1:
        names = ", ".join(dataset_dirs)
        raise ValueError(f"Multiple datasets found under {data_root}: {names}. Use --dataset <name>.")
    raise FileNotFoundError(f"No images found in {data_root} or its dataset folders.")


def next_run_dir(base):
    os.makedirs(base, exist_ok=True)
    runs = [
        int(d[3:])
        for d in os.listdir(base)
        if d.startswith("run") and d[3:].isdigit() and os.path.isdir(os.path.join(base, d))
    ]
    n = max(runs, default=0) + 1
    return os.path.join(base, f"run{n}")


def latest_run_dir(base):
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Output directory not found: {base}")
    runs = [
        d for d in os.listdir(base)
        if d.startswith("run") and d[3:].isdigit() and os.path.isdir(os.path.join(base, d))
    ]
    if not runs:
        raise FileNotFoundError(f"No runN directory found under: {base}")
    runs.sort(key=lambda d: int(d[3:]))
    return os.path.join(base, runs[-1])
