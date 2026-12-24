"""Layout-only regression cases; no model weights/network required."""
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from docx import Document
from docx.oxml.ns import qn
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from src.reconstruction.layout_builder import CoordinateLayoutBuilder
from src.reconstruction.column_bands import find_column_bands

W,H=1000,1400

def row(coords,text,region, label="text",segments=None):
    return {"label":label,"normalized_label":label,"coordinate":coords,"text":text,
            "sub_label":label+"_line_1","region_id":region,"score":.99,
            "segments":segments or [{"type":"text","text":text,"coordinate":coords}]}

def two_columns(start=220, count=7, gap=35, end_text=False):
    result=[]
    for k in range(count):
        y=start+k*gap
        result.extend([row([80,y,450,y+24],f"Left column sentence {k+1}.",10),
                       row([550,y+4,920,y+28],f"Right column sentence {k+1}.",20)])
    return result

def table_box():
    # 3 uneven columns and 3 rows, horizontal and vertical merges.
    xs=[100,250,530,900]; ys=[550,595,640,700]
    cells=[
        (0,0,1,2,"Merged heading"),(0,2,1,1,"Value"),
        (1,0,2,1,"Group"),(1,1,1,1,"Name"),(1,2,1,1,"100"),
        (2,1,1,1,"Next"),(2,2,1,1,"200")
    ]
    return {"coordinate":[xs[0],ys[0],xs[-1],ys[-1]],"label":"table",
            "normalized_label":"table","table":{"rows":3,"cols":3,"cells":[
                {"row":r,"col":c,"rowspan":rs,"colspan":cs,"text":t,
                 "coordinate":[xs[c],ys[r],xs[c+cs],ys[r+rs]]} for r,c,rs,cs,t in cells]}}

def layout(boxes):
    return CoordinateLayoutBuilder().build(boxes,W,H)

class GeneralizationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image=np.full((H,W,3),255,np.uint8)

    def build(self,boxes,**opts):
        r=AbsoluteDocxRebuilder(RebuildConfig(**opts))
        result=Path(self.tmp.name)/"test.docx"
        r.build(self.image,boxes,result)
        doc=Document(result)
        self.assertNotIn("<w:framePr",doc.element.xml)
        self.assertNotIn("<w:txbxContent",doc.element.xml)
        return doc,r

    def test_two_column_article_is_not_split_into_header_and_footer(self):
        boxes=two_columns(start=90,count=9)
        doc,r=self.build(boxes)
        self.assertEqual([g["kind"] for g in r.structure_report],["body_columns"])
        self.assertEqual(len(doc.tables),1)
        left,right=doc.tables[0].rows[0].cells
        self.assertIn("Left column sentence 9.",left.text)
        self.assertIn("Right column sentence 9.",right.text)
        self.assertNotIn("Right column",left.text)
        self.assertNotIn("Left column",right.text)
        self.assertEqual(len(r.render_order),len(boxes))
        self.assertTrue(all(i.bbox[2]<500 for i in r.render_order[:9]))

    def test_article_between_spanning_title_and_table(self):
        boxes=[row([90,80,910,115],"Article title",1,"doc_title")]+two_columns()+[table_box()]
        doc,r=self.build(boxes)
        self.assertEqual([g["kind"] for g in r.structure_report],["line","body_columns","table"])
        self.assertEqual(len(doc.tables),2)
        self.assertIn("Article title",doc.paragraphs[0].text)

    def test_two_separate_column_bands(self):
        boxes=two_columns(start=110,count=7)+[row([80,420,920,452],"A spanning heading",100,"paragraph_title")]
        boxes+= [dict(b,region_id=b["region_id"]+100) for b in two_columns(start=490,count=7)]
        doc,r=self.build(boxes)
        self.assertEqual([g["kind"] for g in r.structure_report],["body_columns","line","body_columns"])
        self.assertEqual(len(r.render_order),len(boxes))

    def test_short_side_by_side_header_is_not_body_columns(self):
        boxes=two_columns(start=90,count=3)
        boxes.extend([row([80,y,920,y+25],"Ordinary body text",99)
                      for y in (310,345,380,415)])
        self.assertFalse(find_column_bands(layout(boxes).items,W,H))
        doc,r=self.build(boxes)
        self.assertEqual(r.structure_report[0]["kind"],"header")
        self.assertEqual(len(r.render_order),len(boxes))

    def test_single_column_no_signature(self):
        boxes=[row([80,y,920,y+26],"Normal single column line",1) for y in range(100,500,36)]
        doc,r=self.build(boxes)
        self.assertFalse(doc.tables)
        self.assertFalse(any(g["kind"] in {"header","footer","body_columns"} for g in r.structure_report))
        self.assertEqual(len(r.render_order),len(boxes))

    def test_uneven_real_table_grid_and_spans(self):
        doc,r=self.build([table_box()])
        t=doc.tables[0]
        widths=[c.width.twips for c in t.columns]
        self.assertLess(widths[0],widths[1])
        self.assertLess(widths[1],widths[2])
        self.assertAlmostEqual(widths[0]/sum(widths),150/800,places=3)
        self.assertEqual(t.cell(0,0)._tc,t.cell(0,1)._tc)
        self.assertEqual(t.cell(1,0)._tc,t.cell(2,0)._tc)
        self.assertEqual(t.cell(2,2).text,"200")
        self.assertEqual(t.cell(1,1).width.twips,widths[1])
        self.assertEqual(t.cell(2,2).width.twips,widths[2])

    def test_invalid_grid_samples_still_monotonic(self):
        b=table_box()
        b["table"]["cells"][2]["coordinate"]=[890,595,1100,700]
        rb=AbsoluteDocxRebuilder()
        xs,_=rb._infer_grid_edges(b["coordinate"],3,3,b["table"]["cells"])
        self.assertEqual(xs[0],100)
        self.assertEqual(xs[-1],900)
        self.assertTrue(all(a<b for a,b in zip(xs,xs[1:])))

    def test_mixed_inline_math_preserved(self):
        b=row([80,300,900,335],"Giá trị =",1,segments=[
            {"type":"text","text":"Giá trị =","coordinate":[80,300,250,335]},
            {"type":"formula","latex":r"\frac{x}{2}","coordinate":[270,294,390,340]},
            {"type":"text","text":"khi x dương.","coordinate":[405,300,800,335]}])
        doc,r=self.build([b])
        self.assertEqual(len(r.render_order),1)
        self.assertTrue(doc.element.xpath(".//m:oMath"))
        self.assertIn("khi x dương.",doc.paragraphs[0].text)

    def test_picture_in_column_and_separate_caption(self):
        boxes=two_columns(start=130,count=9)
        boxes.append({"label":"image","normalized_label":"image","coordinate":[80,460,420,550]})
        boxes.append(row([80,555,420,580],"Figure caption",30,"figure_title"))
        cv2.rectangle(self.image,(80,460),(420,550),(20,80,140),-1)
        doc,r=self.build(boxes)
        self.assertEqual(len(doc.inline_shapes),1)
        self.assertEqual(len(r.render_order),len(boxes))
        self.assertIn("Figure caption",doc.tables[0].cell(0,0).text)

    def test_feature_can_be_disabled(self):
        boxes=two_columns(start=400,count=7)
        doc,r=self.build(boxes,enable_body_column_bands=False)
        self.assertFalse(any(g["kind"]=="body_columns" for g in r.structure_report))
        self.assertEqual(len(r.render_order),len(boxes))

if __name__=="__main__":
    unittest.main()
