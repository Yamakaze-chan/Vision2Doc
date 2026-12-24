"""V21 tests: physical geometry, guardrails, and sparse-cell OCR routing."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from docx import Document
from docx.enum.text import WD_LINE_SPACING
from src.core.sparse_cell import sparse_cell_crop
from src.reconstruction.adaptive_geometry import estimate_page_geometry, median_pitch_pt
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from test_runtime_safety import load_functions
from test_layout_generalization import row, table_box


class AdaptiveGeometryTests(unittest.TestCase):
    def test_page_geometry_gate(self):
        items = [SimpleNamespace(bbox=[100, 120+i*70, 900, 140+i*70]) for i in range(8)]
        ink = {id(i): {"bbox": i.bbox, "glyph_height": 20} for i in items}
        g = estimate_page_geometry(items, ink, 1000, 1414, 210, 297)
        self.assertIsNotNone(g)
        self.assertAlmostEqual(g.margin_left_mm, 19.8)
        self.assertAlmostEqual(g.sx_pt, g.sy_pt, places=3)
        self.assertIsNone(estimate_page_geometry(items[:5], ink, 1000, 1414, 210, 297))
        self.assertIsNone(estimate_page_geometry(items, ink, 1000, 900, 210, 297))
        self.assertIsNone(estimate_page_geometry(items, {}, 1000, 1414, 210, 297))
        items.append(SimpleNamespace(bbox=[70, 1350, 900, 1380]))
        self.assertIsNone(estimate_page_geometry(items, ink, 1000, 1414, 210, 297))

    def test_pitch_ignores_large_paragraph_gaps(self):
        boxes = [[80,y,900,y+20] for y in (100,132,164,300)]
        self.assertAlmostEqual(median_pitch_pt(boxes,.5,12.),16.)

    def test_editable_flow_with_geometry_and_legacy_switch(self):
        img = np.full((1414,1000,3),255,np.uint8)
        boxes = []
        line = "This is a long editable line with ordinary words and spacing"
        for i in range(8):
            y=180+i*40
            cv2.putText(img,line,(90,y+25),cv2.FONT_HERSHEY_SIMPLEX,.78,(0,0,0),1,cv2.LINE_AA)
            boxes.append(row([80,y,960,y+30],line,1))
        # A real table after the text is preserved as a native Word table.
        boxes.append(table_box())
        boxes[-1]["table"]["span_reliable"]=True
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            for enabled in (True, False):
                rb=AbsoluteDocxRebuilder(RebuildConfig(enable_adaptive_page_geometry=enabled))
                path=Path(tmp)/f"{enabled}.docx"
                rb.build(img,boxes,path)
                doc=Document(path)
                self.assertEqual(rb.geometry_report["enabled"],enabled)
                self.assertEqual(len(rb.render_order),len(boxes))
                self.assertEqual(len(doc.tables),1)
                self.assertEqual(doc.tables[0].cell(2,2).text,"200")
                body=[p for p in doc.paragraphs if line in p.text]
                self.assertEqual(sum(p.text.count(line) for p in body),8)
                self.assertNotIn("<w:framePr",doc.element.xml)
                self.assertNotIn("<w:txbxContent",doc.element.xml)
                if enabled:
                    self.assertTrue(any(p.paragraph_format.line_spacing_rule==WD_LINE_SPACING.AT_LEAST for p in body))
                    self.assertTrue(any("\n" in p.text for p in body))
                    self.assertTrue(any(r.height is not None for r in doc.tables[0].rows))
                else:
                    self.assertTrue(all(r.height is None for r in doc.tables[0].rows))


class SparseCellTests(unittest.TestCase):
    def setUp(self):
        self.img=np.full((120,240,3),255,np.uint8)
        self.box=[10,5,230,115]

    def test_blank_border_and_speck_rejected(self):
        self.assertIsNone(sparse_cell_crop(self.img,self.box))
        cv2.rectangle(self.img,(10,5),(229,114),(0,0,0),1)
        self.img[45,70]=0
        self.assertIsNone(sparse_cell_crop(self.img,self.box))
        self.assertIsNone(sparse_cell_crop(self.img,[10,5,10,115]))

    def test_sparse_symbol_crop_routed_to_existing_ocr(self):
        cv2.putText(self.img,"V",(35,48),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1,cv2.LINE_AA)
        ns=load_functions("main.py",{"has_ink","inset_bbox","read_cell","read_mixed_line","assign_formula_boxes_to_lines"},{
            "cv2":cv2,"np":np,"sparse_cell_crop":sparse_cell_crop,
            "merge_formula_boxes_for_line":lambda *args:[],
        })
        self.assertFalse(ns["has_ink"](self.img,self.box))
        bbox=sparse_cell_crop(self.img,self.box)
        self.assertIsNotNone(bbox)
        self.assertTrue(ns["has_ink"](self.img,bbox))
        self.assertLess(bbox[2]-bbox[0],40)
        calls=[]
        def recognize(image,crop):
            calls.append(crop)
            return "MODEL_OUTPUT"  # Mock output, not claimed character recognition.
        def split(*args):
            self.fail("Sparse single glyph should not go through line splitter")
        with redirect_stdout(io.StringIO()) as log:
            result=ns["read_cell"](self.img,self.box,SimpleNamespace(split_block=split),
                  SimpleNamespace(read_line=recognize),None)
        self.assertEqual(calls,[bbox])
        self.assertEqual(result["text"],"MODEL_OUTPUT")
        self.assertIn("[SPARSE CELL OCR]",log.getvalue())
        self.assertEqual(ns["read_cell"](np.full_like(self.img,255),self.box,None,None,None),{"text":"","lines":[]})

    def test_two_distant_components_do_not_become_one_line(self):
        cv2.putText(self.img,"V",(35,48),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1)
        cv2.putText(self.img,"V",(35,95),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,0,0),1)
        self.assertIsNone(sparse_cell_crop(self.img,self.box))


if __name__ == "__main__":
    unittest.main()
