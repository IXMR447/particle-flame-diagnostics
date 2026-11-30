import unittest
from pathlib import Path
from types import SimpleNamespace

import schema
from server import normalize_stages
from engine.particle_sequence import segment_frames, assign_segment_tracks


class WorkflowOrderTests(unittest.TestCase):
    def test_flames_always_follow_particles_even_if_reversed(self):
        self.assertEqual(normalize_stages(["2"]), ["1", "2"])
        self.assertEqual(normalize_stages(["2", "1", "2"]), ["1", "2"])
        self.assertEqual(normalize_stages(["1"]), ["1"])
        with self.assertRaises(ValueError):
            normalize_stages(["3"])

    def test_missing_source_frames_split_even_if_packed_indices_are_adjacent(self):
        self.assertEqual(segment_frames([Path(n) for n in ("17.png", "18.png", "25.png", "26.png")], True), [[0, 1], [2, 3]])
        self.assertEqual(segment_frames([Path("a.png"), Path("b.png")], True), [[0], [1]])

    def test_identical_local_ids_never_join_across_segments(self):
        calls = []
        def assign(group, **kwargs):
            calls.append([d.frame_index for d in group])
            for d in group:
                d.track_id = 1
        rp = SimpleNamespace(assign_tracks_motion=assign, link_tracks_across_gaps=lambda *a, **k: 0)
        detections = [SimpleNamespace(frame_index=i, track_id=None) for i in range(4)]
        assign_segment_tracks(rp, detections, [[0, 1], [2, 3]], schema.defaults())
        self.assertEqual(calls, [[0, 1], [2, 3]])
        self.assertEqual([d.track_id for d in detections], [1, 1, 2, 2])
