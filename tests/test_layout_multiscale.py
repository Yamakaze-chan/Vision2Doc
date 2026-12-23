import unittest

import cv2
import numpy as np

from src.core.layout_multiscale import _tile_refinement_reason


class AdaptiveTileTests(unittest.TestCase):
    def test_tile_skips_when_full_box_explains_ink(self):
        image = np.full((400, 600, 3), 255, np.uint8)
        cv2.putText(image, "hello world", (70, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        boxes = [{"coordinate": [55, 145, 390, 210], "detect_source": "full"},
                 {"coordinate": [55, 220, 390, 250], "detect_source": "full"},
                 {"coordinate": [55, 270, 390, 300], "detect_source": "full"}]
        needs, reason, _ = _tile_refinement_reason(image, [0, 0, 600, 400], boxes)
        self.assertFalse(needs)
        self.assertEqual(reason, "full_pass_sufficient")

    def test_tile_runs_when_ink_is_uncovered(self):
        image = np.full((400, 600, 3), 255, np.uint8)
        cv2.putText(image, "missed", (360, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
        boxes = [{"coordinate": [50, 50, 150, 80], "detect_source": "full"},
                 {"coordinate": [50, 100, 150, 130], "detect_source": "full"},
                 {"coordinate": [50, 150, 150, 180], "detect_source": "full"}]
        needs, reason, metrics = _tile_refinement_reason(image, [0, 0, 600, 400], boxes)
        self.assertTrue(needs)
        self.assertEqual(reason, "uncovered_ink")
        self.assertGreater(metrics["uncovered_ink_ratio"], 0.075)


if __name__ == "__main__":
    unittest.main()
