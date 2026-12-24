"""V19 regression tests for padded header regions and compact editable tables."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig

W,H=1240,1754

def row(box,text,region,label="text"):
    return {"label":label,"normalized_label":label,"coordinate":box,"region_id":region,
            "score":.98,"text":text,"sub_label":label+"_line_1",
            "segments":[{"type":"text","coordinate":box,"text":text}]}

def header_boxes():
    return [
        row([98,51,683,82],"LEFT LONG HEADING FOR THE FIRST ORGANIZATION",1,"doc_title"),
        row([557,51,1157,82],"RIGHT LONG HEADING FOR THE SECOND ORGANIZATION",2,"doc_title"),
        row([98,89,683,110],"Left second line",1,"doc_title"),
        row([557,87,1157,113],"Right second line",2,"doc_title"),
        row([98,144,576,178],"Left identifier",3),
        row([601,144,1190,223],"A long date and place line from the right header",4),
        row([98,181,576,215],"Left subject line",3),
        row([98,217,576,243],"Left subject continuation",3),
        row([487,284,855,312],"Recipient heading",5,"paragraph_title"),
        row([170,350,1170,390],"Body text outside the table",6),
        row([170,391,1170,412],"body continuation.",6)
    ]

def table_box():
    xs=[154,501,887,1181]; ys=[609,665,1027,1315]
    values=[
       ["Heading A","Heading B","Heading C"],
       ["First line\nSecond line","A substantial source row with many words\nAnother source line\nA third physical line","Text in the right cell"],
       ["1/67 Example address\nKeep line breaks","Longer editable cell text","Final cell"]
    ]
    return {"label":"table","normalized_label":"table","coordinate":[xs[0],ys[0],xs[-1],ys[-1]],
            "table":{"rows":3,"cols":3,"cells":[
                {"row":r,"col":c,"rowspan":1,"colspan":1,
                 "coordinate":[xs[c],ys[r],xs[c+1],ys[r+1]],"text":values[r][c]} for r in range(3) for c in range(3)]}}

class PaginationTests(unittest.TestCase):
    def build(self,boxes,cfg=None):
        im=np.full((H,W,3),255,np.uint8)
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path=Path(temp.name)/"out.docx"
        r=AbsoluteDocxRebuilder(cfg)
        r.build(im,boxes,path)
        return r,Document(path)

    def test_padded_header_has_two_columns_and_recipient_stays_in_body(self):
        r,d=self.build(header_boxes())
        self.assertEqual(r.structure_report[0],{"kind":"header","columns":[5,3]})
        self.assertEqual(len(d.tables),1)
        left,right=d.tables[0].rows[0].cells
        self.assertIn("LEFT LONG",left.text)
        self.assertIn("RIGHT LONG",right.text)
        self.assertNotIn("Recipient heading",right.text)
        self.assertTrue(any("Recipient heading" in p.text for p in d.paragraphs))
        self.assertEqual(len(r.render_order),len(header_boxes()))
        # All four source title lines use the same capped font size.
        sizes={run.font.size.pt for c in (left,right) for p in c.paragraphs[:2] for run in p.runs if run.text}
        self.assertEqual(len(sizes),1)
        self.assertTrue(9.5<=next(iter(sizes))<=13)

    def test_overlapping_boxes_without_anchor_not_forced_into_header(self):
        boxes=header_boxes()[:4]+header_boxes()[8:]
        r,d=self.build(boxes)
        self.assertFalse(any(g["kind"]=="header" for g in r.structure_report))
        self.assertEqual(len(r.render_order),len(boxes))

    def test_compact_table_preserves_all_cell_text_and_widths(self):
        b=table_box()
        r,d=self.build([b])
        t=d.tables[0]
        self.assertEqual(len(t.rows),3)
        self.assertEqual(len(t.columns),3)
        for source in b["table"]["cells"]:
            c=t.cell(source["row"],source["col"])
            self.assertEqual(c.text,source["text"])
            self.assertEqual(c.vertical_alignment,WD_CELL_VERTICAL_ALIGNMENT.TOP)
            for p in c.paragraphs:
                self.assertEqual(p.paragraph_format.space_after.pt,0)
                self.assertEqual(p.paragraph_format.line_spacing,1.0)
                self.assertTrue(all(10.5<=run.font.size.pt<=12 for run in p.runs if run.text))
        self.assertTrue(all(row.height is None for row in t.rows))
        self.assertNotIn("<w:framePr",d.element.xml)
        self.assertNotIn("<w:txbxContent",d.element.xml)

    def test_header_and_table_and_trailing_content_retained(self):
        boxes=header_boxes()+[table_box(),
              row([140,1338,1130,1370],"Content after the table",30),
              row([140,1410,900,1435],"Another closing paragraph",31)]
        r,d=self.build(boxes)
        self.assertEqual(len(r.render_order),len(boxes))
        self.assertEqual(len(d.tables),2)
        self.assertIn("Content after the table", "\n".join(p.text for p in d.paragraphs))
        self.assertIn("Another closing paragraph", "\n".join(p.text for p in d.paragraphs))

if __name__=="__main__":
    unittest.main()
