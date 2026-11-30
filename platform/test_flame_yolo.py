import unittest
from pathlib import Path

import numpy as np

import schema
from engine.flame_yolo import pack_labels, sequence_break


class FlameContractTests(unittest.TestCase):
    def test_gap_resets_tracking_but_consecutive_frames_do_not(self):
        self.assertFalse(sequence_break(Path("000018.png"), Path("000019.png")))
        self.assertTrue(sequence_break(Path("000019.png"), Path("000025.png")))

    def test_masks_keep_small_overlapping_instance_and_uint16_labels(self):
        large = np.ones((6, 6), dtype=bool)
        small = np.zeros((6, 6), dtype=bool)
        small[2:4, 2:4] = True
        labels = pack_labels([small, large])
        self.assertEqual(labels.dtype, np.uint16)
        self.assertEqual(int(labels[2, 2]), 1)
        self.assertEqual(int(labels[0, 0]), 2)
        self.assertEqual(int((labels > 0).sum()), 36)

    def test_flame_weight_does_not_replace_particle_weight(self):
        values = schema.coerce({"weights_flame": "flame.pt", "weights_yolo": "particle.pt"})
        self.assertEqual(values["weights_flame"], "flame.pt")
        self.assertEqual(values["weights_yolo"], "particle.pt")
        self.assertEqual(values["flame_backend"], "yolo")


if __name__ == "__main__":
    unittest.main()
