"""Regression checks for data import, provenance and reversible human review.

Run: python -m unittest discover -s platform -p test_workspace.py -v
Fixtures live in temporary directories; real datasets and tasks are untouched.
"""
import csv
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from types import SimpleNamespace

import workspace_api as api


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="flame-workspace-test-")
        self.root = Path(self.temp.name)
        self.job = SimpleNamespace(id="fixture", dir=self.root)

    def tearDown(self):
        self.temp.cleanup()

    def write_csv(self, rel, fields, records):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
        return path

    def test_flame_insights_empty_candidates_do_not_claim_missing_data_or_provider(self):
        self.write_csv("stage2/flame_frames.csv", ["filename", "flame_area"], [
            {"filename": "000017.png", "flame_area": 100},
            {"filename": "000025.png", "flame_area": 900},
        ])
        result = api.insights(self.job)
        self.assertEqual(result["events"], [])
        self.assertIn("已读取分析结果", result["message"])
        self.assertIn("未建立粒火对应", result["message"])
        self.assertNotIn("大模型尚未配置", result["message"])

    def test_import_cannot_escape_or_overwrite(self):
        data_root = self.root / "datasets"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("../../outside.png", b"\x89PNG\r\n\x1a\nfixture")
        first = api.import_zip(data_root, buffer.getvalue(), "original")
        second = api.import_zip(data_root, buffer.getvalue(), "original")
        self.assertNotEqual(first["dataset"], second["dataset"])
        self.assertFalse((self.root / "outside.png").exists())
        self.assertTrue((data_root / first["dataset"] / "outside.png").is_file())

    def test_sparse_flame_summary_has_no_particle_claim_or_packed_time(self):
        self.job.params = {"fps": 25000}
        self.write_csv("stage2/flame_frames.csv", ["filename", "flame_area"], [
            {"filename": "000017.png", "flame_area": 100},
            {"filename": "000018.png", "flame_area": 300},
        ])
        (self.root / "stage2" / "flame_summary.json").write_text(json.dumps({
            "sequence_contiguous": False, "training_overlap": True, "particle_association": False,
        }), encoding="utf-8")
        result = api.insights(self.job)
        self.assertIsNone(result["fps"])
        self.assertFalse(result["analysis"]["particle_available"])
        self.assertEqual(result["analysis"]["flame_frames"], 2)
        self.assertTrue(result["analysis"]["training_overlap"])
        self.assertEqual(len(result["events"]), 1)
        self.assertIsNone(result["events"][0]["time_ms"])

    def test_duplicate_names_and_nonimages_are_rejected(self):
        for names in (("a/image.png", "b/image.png"), ("image.png",)):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as archive:
                for name in names:
                    archive.writestr(name, b"not an image")
            with self.assertRaises(ValueError):
                api.import_zip(self.root / "datasets", buffer.getvalue(), "invalid")

    def test_import_creates_isolated_experiment_workspace(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("frame_0001.png", b"\x89PNG\r\n\x1a\nfixture")
        created = api.create_workspace(
            self.root / "workspaces", self.root / "data", buffer.getvalue(), "低氧工况 A"
        )["workspace"]
        workspace_dir = self.root / "workspaces" / created["id"]
        self.assertEqual(created["name"], "低氧工况 A")
        self.assertTrue((workspace_dir / "workspace.json").is_file())
        self.assertTrue((workspace_dir / "stage1").is_dir())
        self.assertTrue((workspace_dir / "stage2").is_dir())
        self.assertTrue((workspace_dir / "stage3").is_dir())
        self.assertTrue(Path(created["dataset_dir"], "frame_0001.png").is_file())
        listed = api.list_workspaces(self.root / "workspaces")
        self.assertEqual([item["id"] for item in listed], [created["id"]])
        api.delete_workspace(self.root / "workspaces", self.root / "data", created["id"])
        self.assertFalse(workspace_dir.exists())
        self.assertFalse((self.root / "data" / ".workspace_data" / created["id"]).exists())

    def evidence_fixture(self):
        path = self.write_csv("stage2/correspondence.csv", ["filename", "flame_area"], [
            {"filename": "0001.png", "flame_area": 100},
            {"filename": "0002.png", "flame_area": 300},
            {"filename": "0003.png", "flame_area": 305},
        ])
        self.write_csv("stage1/result.csv", ["track_id", "frame_index", "frame", "interpolated", "track_quality"], [
            {"track_id": "1", "frame_index": 0, "frame": "0001.png", "interpolated": False, "track_quality": "ok"},
            {"track_id": "2", "frame_index": 1, "frame": "0002.png", "interpolated": False, "track_quality": "short"},
            {"track_id": "3", "frame_index": 2, "frame": "0003.png", "interpolated": True, "track_quality": "short"},
        ])
        return path

    def test_evidence_and_review_preserve_predictions(self):
        prediction = self.evidence_fixture()
        original = prediction.read_bytes()
        events = api.insights(self.job)["events"]
        self.assertEqual(len(events), 2)  # one jump; one real track onset, no interpolated onset
        self.assertIn("200%", events[0]["summary"])
        self.assertEqual(events[1]["frame"], "0002.png")
        first = api.save_review(self.job, {"event_id": events[0]["id"], "decision": "false_positive", "note": "真实点火，排除算法异常"})
        self.assertEqual(first["review"]["label"], "判为误报")
        api.save_review(self.job, {"event_id": events[0]["id"], "decision": "pending", "note": "增加一条意见，保留上一条核验"})
        self.assertEqual(len(api.read_reviews(self.job)), 2)
        self.assertEqual(prediction.read_bytes(), original)
        self.assertEqual(api.insights(self.job)["events"][0]["review_status"], "待进一步确认")
        with self.assertRaises(ValueError):
            api.save_review(self.job, {"event_id": "invented", "decision": "confirmed", "note": "invalid"})

    def test_empty_evidence_is_not_fabricated(self):
        self.assertEqual(api.insights(self.job)["events"], [])
        self.assertEqual(api.read_reviews(self.job), [])
        with self.assertRaises(ValueError):
            api.child(self.root, "../outside.mp4")

    def test_joint_observation_speed_disappearance_and_time_window(self):
        self.job.params = {"fps": 1000}
        self.write_csv("stage1/result.csv", ["track_id", "frame_index", "frame", "speed_px_s", "interpolated"], [
            {"track_id": "1", "frame_index": 0, "frame": "f1.png", "speed_px_s": ""},
            {"track_id": "1", "frame_index": 1, "frame": "f2.png", "speed_px_s": 10},
            {"track_id": "1", "frame_index": 2, "frame": "f3.png", "speed_px_s": 30},
            {"track_id": "2", "frame_index": 3, "frame": "f4.png", "speed_px_s": ""},
            {"track_id": "1", "frame_index": 3, "frame": "f4.png", "speed_px_s": 999, "interpolated": True},
        ])
        self.write_csv("stage2/correspondence.csv", ["filename", "flame_area"], [
            {"filename": "f2.png", "flame_area": 100}, {"filename": "f3.png", "flame_area": 200},
        ])
        data = api.insights(self.job)
        speed = next(e for e in data["events"] if e["kind"] == "颗粒速度变化")
        self.assertEqual(speed["time_ms"], 2)
        self.assertEqual([f["index"] for f in speed["window"]], [0, 1, 2, 3])
        ends = [e for e in data["events"] if e["kind"] == "颗粒消失线索"]
        self.assertEqual([e["frame"] for e in ends], ["f3.png"])
        self.assertTrue(any(m["particle_id"] == speed["id"] and m["delta_ms"] == 0 for m in data["matches"]))
        # Unknown acquisition rate never invents milliseconds.
        self.job.params = {}
        self.assertTrue(all(e["time_ms"] is None for e in api.insights(self.job)["events"]))

    def test_sequence_order_and_missing_correspondence_rows(self):
        raw = self.root / "raw"
        raw.mkdir()
        for name in ("f1.png", "f2.png", "f10.png"):
            (raw / name).touch()
        (self.root / "config.json").write_text(json.dumps({"dataset_dir": str(raw)}), encoding="utf-8")
        self.job.params = {"fps": 2000}
        self.write_csv("stage2/correspondence.csv", ["filename", "flame_area"], [
            {"filename": "f1.png", "flame_area": 100}, {"filename": "f10.png", "flame_area": 300},
        ])
        self.assertEqual(api.insights(self.job)["events"], [])
        self.write_csv("stage2/correspondence.csv", ["filename", "flame_area"], [
            {"filename": "f2.png", "flame_area": 100}, {"filename": "f10.png", "flame_area": 300},
        ])
        event = api.insights(self.job)["events"][0]
        self.assertEqual(event["frame_index"], 2)
        self.assertEqual(event["time_ms"], 1)
        self.assertEqual([f["frame"] for f in event["window"]], ["f1.png", "f2.png", "f10.png"])

    def test_http_insights_reviews_and_media_contract(self):
        import server
        from http.server import ThreadingHTTPServer
        self.evidence_fixture()
        self.job.status = "done"
        original_jobs = server.JOBS
        server.JOBS = {"fixture": self.job}
        http = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        thread = threading.Thread(target=http.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{http.server_port}/api/jobs/fixture"
        try:
            with urllib.request.urlopen(base + "/insights", timeout=5) as response:
                evidence = json.load(response)
            self.assertEqual(len(evidence["events"]), 2)
            body = json.dumps({"event_id": evidence["events"][0]["id"], "decision": "confirmed", "note": "HTTP 核验测试"}).encode()
            request = urllib.request.Request(base + "/reviews", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=5) as response:
                self.assertEqual(json.load(response)["review"]["label"], "确认异常")
            with urllib.request.urlopen(base + "/reviews", timeout=5) as response:
                self.assertEqual(len(json.load(response)["reviews"]), 1)
            with urllib.request.urlopen(base + "/media", timeout=5) as response:
                self.assertEqual(json.load(response)["files"], [])
            with self.assertRaises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(base.replace("fixture", "unknown") + "/insights", timeout=5)
            self.assertEqual(error.exception.code, 404)
        finally:
            http.shutdown()
            http.server_close()
            thread.join(timeout=5)
            server.JOBS = original_jobs

    def test_merge_duration_and_letterboxing(self):
        import cv2
        import numpy as np
        from engine.merge_video import merge
        clips = []
        for index, (width, height, rate) in enumerate(((80, 60, 10), (60, 80, 20))):
            clip = self.root / f"clip_{index}.avi"
            writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), rate, (width, height))
            self.assertTrue(writer.isOpened())
            for _ in range(rate):
                writer.write(np.full((height, width, 3), (30, 90, 150), np.uint8))
            writer.release()
            clips.append(str(clip))
        target = self.root / "merged.webm"
        merge({"paths": clips, "output": str(target), "fps": 30})
        capture = cv2.VideoCapture(str(target))
        try:
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 60)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), 80)
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)), 60)
        finally:
            capture.release()
        self.assertFalse((self.root / ".partial_merged.webm").exists())


if __name__ == "__main__":
    unittest.main()
