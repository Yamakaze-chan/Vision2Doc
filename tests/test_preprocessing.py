import unittest

import cv2
import numpy as np

from src.preprocessing.document import (
    DocumentPreprocessor,
    detect_document_quad_detailed,
)


class PerspectiveDetectionTests(unittest.TestCase):
    @staticmethod
    def _keystone_page():
        canvas = np.full((1000, 800, 3), 55, np.uint8)
        page = np.full((760, 560, 3), 245, np.uint8)
        cv2.rectangle(page, (0, 0), (559, 759), (210, 210, 210), 3)
        for y in range(90, 700, 42):
            cv2.line(page, (60, y), (500, y), (35, 35, 35), 3)
        src = np.float32([[0, 0], [559, 0], [559, 759], [0, 759]])
        dst = np.float32([[130, 110], [690, 70], [650, 900], [95, 850]])
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(page, matrix, (800, 1000), borderValue=(55, 55, 55))
        mask = cv2.warpPerspective(np.full((760, 560), 255, np.uint8), matrix, (800, 1000), borderValue=0)
        canvas[mask > 0] = warped[mask > 0]
        return canvas

    def test_keystone_page_is_detected_with_confidence(self):
        image = self._keystone_page()
        result = detect_document_quad_detailed(image)
        self.assertIsNotNone(result.points)
        self.assertGreaterEqual(result.confidence, 0.54)
        self.assertTrue(result.should_warp)
        self.assertGreater(result.edge_support, 0.5)

    def test_auto_preprocessor_records_perspective_metadata(self):
        image = self._keystone_page()
        processor = DocumentPreprocessor({
            "mode": "auto",
            "perspective_mode": "auto",
            "illumination": False,
            "clahe": False,
            "sharpen": False,
            "resize": False,
        })
        result = processor.process(image)
        self.assertIsInstance(result.info.get("perspective_detection"), dict)
        self.assertTrue(any(str(step).startswith("perspective_") for step in result.info["steps"]))

    def test_already_rectified_page_is_not_needlessly_warped(self):
        image = np.full((900, 650, 3), 245, np.uint8)
        cv2.rectangle(image, (3, 3), (646, 896), (30, 30, 30), 4)
        for y in range(80, 820, 45):
            cv2.line(image, (50, y), (600, y), (40, 40, 40), 2)
        result = detect_document_quad_detailed(image, min_area_ratio=0.5)
        self.assertIsNotNone(result.points)
        self.assertFalse(result.should_warp)


if __name__ == "__main__":
    unittest.main()
