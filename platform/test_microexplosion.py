"""Behavioral checks for microexplosion screening and evidence integration."""
import unittest
from copy import deepcopy
from engine.microexplosion import detect_candidates
import test_workspace as workspace_tests
import workspace_api


def fixture():
    points = []
    for tid, frames, x, y, area in [(1, (0, 1, 2), 100, 100, 100),
                                   (2, (3, 4), 105, 100, 10),
                                   (3, (3, 4), 95, 100, 10),
                                   (4, (3, 4), 100, 105, 10)]:
        for f in frames:
            points.append(dict(track_id=tid, frame_index=f, frame=f"{f}.bmp",
                               xc_px=x, yc_px=y, area_px2=area, interpolated=False))
    return points


class MicroTests(unittest.TestCase):
    def test_local_split(self):
        events = detect_candidates(fixture(), frame_count=6)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["parent_id"], "1")
        self.assertEqual(events[0]["child_count"], 3)
        self.assertAlmostEqual(events[0]["area_ratio"], .3)

    def test_not_enough_children(self):
        self.assertEqual(detect_candidates([r for r in fixture() if r["track_id"] != 4]), [])

    def test_interpolated_does_not_count(self):
        points = fixture()
        for r in points:
            if r["track_id"] == 4:
                r["interpolated"] = "True"
        self.assertEqual(detect_candidates(points), [])

    def test_single_flash_does_not_count(self):
        self.assertEqual(detect_candidates([r for r in fixture() if not (r["track_id"] == 4 and r["frame_index"] == 4)]), [])

    def test_distant_or_late_births(self):
        for field, value in (("xc_px", 500), ("frame_index", 20)):
            points = deepcopy(fixture())
            for row in points:
                if row["track_id"] == 4:
                    row[field] = value + row["frame_index"] if field == "frame_index" else value
            self.assertEqual(detect_candidates(points), [])

    def test_persisting_parent_is_not_disappearance(self):
        points = fixture() + [dict(fixture()[0], frame_index=5, frame="5.bmp")]
        self.assertEqual(detect_candidates(points), [])

    def test_boundary_exit_and_tracking_disabled(self):
        self.assertEqual(detect_candidates(fixture(), image_size=(105, 200)), [])
        self.assertEqual(detect_candidates(fixture(), {"tracker": "none"}), [])
        self.assertEqual(detect_candidates(fixture(), {"micro_enabled": False}), [])

    def test_one_birth_assigned_once(self):
        points = fixture() + [dict(r, track_id=5, xc_px=101) for r in fixture() if r["track_id"] == 1]
        self.assertEqual(len(detect_candidates(points)), 1)

    def test_radius_evidence_belongs_to_its_parent(self):
        points = fixture() + [dict(r, track_id=9, area_px2=10000, frame_index=r["frame_index"] + 2)
                              for r in fixture() if r["track_id"] == 1]
        event = detect_candidates(points, frame_count=6)[0]
        self.assertEqual(event["radius_px"], 40)


class EvidenceTests(unittest.TestCase):
    setUp = workspace_tests.WorkspaceTests.setUp
    tearDown = workspace_tests.WorkspaceTests.tearDown
    write_csv = workspace_tests.WorkspaceTests.write_csv
    def test_micro_candidate_reaches_review(self):
        records = fixture()
        self.write_csv("stage1/result.csv", list(records[0]), records)
        events = workspace_api.insights(self.job)["events"]
        micro = [e for e in events if e["kind"] == "颗粒微爆候选"]
        self.assertEqual(len(micro), 1)
        self.assertEqual(micro[0]["frame"], "3.bmp")
        self.assertIn("新颗粒 ID", micro[0]["evidence"][1])


if __name__ == "__main__":
    unittest.main()
