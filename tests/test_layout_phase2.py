import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from docx import Document
from src.core.text_row_geometry import repair_merged_text_lines
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from src.reconstruction.layout_builder import CoordinateLayoutBuilder

def box(label, coords, text=None, region=None):
    b={"label":label,"normalized_label":label,"coordinate":coords,"score":.95}
    if text is not None:
        b.update(text=text,sub_label=label+"_line_1",segments=[{"type":"text","coordinate":coords,"text":text}])
    if region is not None:
        b["region_id"]=region
    return b

class Phase2Tests(unittest.TestCase):
    def test_two_physical_rows_are_recovered(self):
        image=np.full((140,500,3),255,np.uint8)
        for text,y in [("First clear text row",45),("Second clear text row",81)]:
            cv2.putText(image,text,(15,y),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),2)
        lines, report=repair_merged_text_lines(image,[[0,15,490,90]])
        self.assertEqual(len(lines),2,lines)
        self.assertEqual(len(report),1)
        self.assertLessEqual(lines[0][3],lines[1][1])
    def test_single_row_not_repaired(self):
        image=np.full((140,500,3),255,np.uint8)
        cv2.putText(image,"Single physical row",(15,55),cv2.FONT_HERSHEY_SIMPLEX,.85,(0,0,0),2)
        lines, report=repair_merged_text_lines(image,[[0,15,490,90]])
        self.assertEqual(len(lines),1)
        self.assertFalse(report)
    def test_picture_owned_caption_only_once(self):
        boxes=[box("image",[500,800,900,1000]),box("figure_title",[620,985,800,1007],"Owned caption"),box("figure_title",[620,1025,800,1045],"Independent caption")]
        layout=CoordinateLayoutBuilder().build(boxes,1000,1400)
        self.assertEqual(len(layout.visual_ownership),1)
        self.assertEqual(len(layout.items),2)
        visual=next(i for i in layout.items if i.kind=="image")
        self.assertEqual(visual.bbox[3],1007)
        self.assertEqual(boxes[0]["coordinate"][3],1000)
    def test_paragraph_group_and_font(self):
        image=np.full((1400,1000,3),255,np.uint8)
        boxes=[]
        for group,y in enumerate([300,480,660]):
            boxes.extend([
                box("text",[120,y,900,y+28],"First line of paragraph",group),
                box("text",[80,y+33,900,y+61],"Second line with text",group),
                box("text",[80,y+66,470,y+94],"Last line.",group),
            ])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"out.docx"
            r=AbsoluteDocxRebuilder(RebuildConfig(formula_mode="linear"))
            r.build(image,boxes,path)
            doc=Document(path)
            paras=[p for p in doc.paragraphs if p.text.strip()]
            self.assertEqual(len(paras),3)
            self.assertTrue(all("First line of paragraph Second line with text Last line."==p.text for p in paras))
            self.assertTrue(all(run.font.size.pt==13 for p in paras for run in p.runs))
            self.assertEqual([g["line_count"] for g in r.structure_report],[3,3,3])
            self.assertNotIn("w:framePr",doc.element.xml)

if __name__=="__main__":
    unittest.main()
