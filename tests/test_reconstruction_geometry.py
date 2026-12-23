import unittest

from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from src.reconstruction.layout_builder import InlineBlock, LayoutItem, LayoutLine


def line(x1, y1, x2, y2, text="x"):
    block = InlineBlock(kind="text", bbox=[x1, y1, x2, y2], label="text", text=text)
    return LayoutItem(kind="line", bbox=[x1, y1, x2, y2], line=LayoutLine([x1, y1, x2, y2], [block]))


class FooterGeometryTests(unittest.TestCase):
    def setUp(self):
        self.rebuilder = AbsoluteDocxRebuilder(RebuildConfig())
        self.rebuilder._img_w = 1000
        self.rebuilder._img_h = 1400

    def test_compact_separated_footer_is_accepted_without_keywords(self):
        body = [line(80, 980, 900, 1010)]
        left = [line(90, 1110, 350, 1140), line(90, 1150, 310, 1180)]
        right = [line(650, 1115, 900, 1145), line(690, 1155, 875, 1185)]
        self.assertTrue(self.rebuilder._footer_has_two_column_geometry(left, right, body + left + right))

    def test_two_column_body_without_separating_gap_is_rejected(self):
        body = [line(80, 1075, 920, 1105)]
        left = [line(90, 1110, 390, 1140), line(90, 1150, 390, 1180)]
        right = [line(610, 1110, 910, 1140), line(610, 1150, 910, 1180)]
        self.assertFalse(self.rebuilder._footer_has_two_column_geometry(left, right, body + left + right))

    def test_font_size_uses_geometry_but_stays_bounded(self):
        self.rebuilder._reference_text_height_px = 20.0
        body = self.rebuilder._font_size_for_label("text", 20.0)
        large_title = self.rebuilder._font_size_for_label("doc_title", 35.0)
        self.assertAlmostEqual(body, self.rebuilder.cfg.body_font_pt, places=2)
        self.assertGreater(large_title, self.rebuilder.cfg.doc_title_font_pt)
        self.assertLessEqual(large_title, self.rebuilder.cfg.adaptive_font_max_pt)


if __name__ == "__main__":
    unittest.main()
