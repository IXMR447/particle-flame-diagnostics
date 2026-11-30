import os

import cv2
import numpy as np

from .io_utils import IMAGE_EXTS, imread_unicode


def annotate_flames(source, out_dir="data/gt", start=None, end=None):
    if os.path.isdir(source):
        images = sorted(os.path.join(source, f) for f in os.listdir(source) if f.lower().endswith(IMAGE_EXTS))
    else:
        images = [source]

    if start is not None or end is not None:
        def frame_of(path):
            try:
                return int(os.path.splitext(os.path.basename(path))[0])
            except ValueError:
                return None

        filtered = []
        for path in images:
            frame = frame_of(path)
            if frame is None or ((start is None or frame >= start) and (end is None or frame <= end)):
                filtered.append(path)
        images = filtered

    if not images:
        print("No images found.")
        return

    os.makedirs(out_dir, exist_ok=True)
    state = {"img": None, "disp": None, "scale": 1.0, "stem": "", "points": [], "polys": []}
    idx = [0]

    def load(i):
        if i >= len(images):
            return False
        img = imread_unicode(images[i])
        if img is None:
            print("Read failed:", images[i])
            return False
        state["img"] = img
        state["stem"] = os.path.splitext(os.path.basename(images[i]))[0]
        state["points"] = []
        state["polys"] = []
        state["scale"] = min(1.0, 1000.0 / img.shape[1])
        state["disp"] = cv2.resize(img, None, fx=state["scale"], fy=state["scale"])
        idx[0] = i
        return True

    def save():
        if not state["polys"]:
            print("(No closed polygon to save.)")
            return False
        h, w = state["img"].shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for poly in state["polys"]:
            pts = np.array([[int(p[0]), int(p[1])] for p in poly], np.int32)
            cv2.fillPoly(mask, [pts], 255)
        out = os.path.join(out_dir, state["stem"] + "_mask.png")
        cv2.imencode(".png", mask)[1].tofile(out)
        print("Saved:", out)
        return True

    def redraw():
        disp = state["disp"].copy()
        scale = state["scale"]
        if state["polys"]:
            overlay = disp.copy()
            for poly in state["polys"]:
                pts = np.array([[int(p[0] * scale), int(p[1] * scale)] for p in poly], np.int32)
                cv2.fillPoly(overlay, [pts], (0, 0, 255))
            disp = cv2.addWeighted(overlay, 0.5, disp, 0.5, 0)
        for point in state["points"]:
            cv2.circle(disp, (int(point[0] * scale), int(point[1] * scale)), 3, (0, 255, 0), -1)
        if len(state["points"]) > 1:
            arr = np.array([[int(p[0] * scale), int(p[1] * scale)] for p in state["points"]], np.int32)
            cv2.polylines(disp, [arr], False, (0, 255, 0), 1)
        tip = "Left: add | Right: close+save | s: save | u: undo | r: reset | n: next | q/Esc: quit"
        cv2.putText(disp, tip, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(disp, f"{idx[0] + 1}/{len(images)}  {state['stem']}", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.imshow("annotate", disp)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["points"].append((x / state["scale"], y / state["scale"]))
            redraw()
        elif event == cv2.EVENT_RBUTTONDOWN and len(state["points"]) >= 3:
            state["polys"].append(list(state["points"]))
            state["points"] = []
            save()
            redraw()

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_mouse)
    if not load(0):
        return
    redraw()

    while True:
        key = cv2.waitKey(30) & 0xFF
        try:
            visible = cv2.getWindowProperty("annotate", cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = 0
        if visible < 1 or key in (ord("q"), 27):
            save()
            break
        if key == ord("s"):
            save()
        elif key == ord("u") and state["points"]:
            state["points"].pop()
            redraw()
        elif key == ord("r"):
            state["points"] = []
            state["polys"] = []
            redraw()
        elif key == ord("n"):
            save()
            if idx[0] + 1 < len(images):
                load(idx[0] + 1)
                redraw()

    cv2.destroyAllWindows()
