import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from engine.overview_video import build_overview
from workspace_api import list_media
from types import SimpleNamespace


class OverviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.images = self.root / "input"
        self.images.mkdir()
        (self.root / "stage1").mkdir()
        for name in ("10.png", "2.png", "1.png"):
            self.write_image(self.images / name)
        (self.root / "stage1" / "masks.json").write_text(json.dumps({"frames": {
            "2.png": [{"track_id": 7, "polygon": [[70, 70], [80, 70], [80, 80], [70, 80]]}]
        }}), encoding="utf-8")
        self.cfg = dict(dataset_dir=str(self.images), params={"fps": 30, "video_slowdown": 5})

    def tearDown(self):
        self.temp.cleanup()

    def write_image(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", np.full((100, 160, 3), 70, np.uint8))
        self.assertTrue(ok)
        encoded.tofile(str(path))

    def test_all_frames_including_no_detections_and_playable_codec(self):
        result = build_overview(self.root, self.cfg)
        self.assertEqual(result["frames"], 3)
        self.assertEqual(result["flame_status"], "not_analyzed")
        cap = cv2.VideoCapture(str(self.root / result["path"]))
        try:
            self.assertEqual(cap.get(cv2.CAP_PROP_FPS), 6)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
            self.assertEqual("".join(chr((fourcc >> (8*i)) & 255) for i in range(4)).upper(), "VP80")
            self.assertTrue(cap.read()[0])
        finally:
            cap.release()
        media = list_media(SimpleNamespace(dir=self.root))
        self.assertEqual(media["overview"]["frames"], 3)
        self.assertEqual(media["files"][0]["category"], "overview")
        self.assertTrue(media["files"][0]["browser_playable"])

    def test_limit_natural_order_and_partial_flames(self):
        self.write_image(self.root / "stage2/combined/1.png")
        self.write_image(self.root / "stage2/flames/1.png")
        self.cfg["params"]["limit"] = 2
        result = build_overview(self.root, self.cfg)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["flame_frames"], 1)
        self.assertEqual(result["flame_status"], "partial")

    def test_dimension_mismatch_does_not_publish_video(self):
        ok, encoded = cv2.imencode(".png", np.zeros((80, 100, 3), np.uint8))
        encoded.tofile(str(self.images / "2.png"))
        with self.assertRaises(ValueError):
            build_overview(self.root, self.cfg)
        self.assertFalse((self.root / "overview/diagnostic.webm").exists())


if __name__ == "__main__":
    unittest.main()
