"""V23 unit tests, no Paddle, VietOCR, OpenCV or Office imports."""
import io
import unittest
from unittest.mock import patch
import numpy as np
from docx import Document
from docx.enum.table import WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_LINE_SPACING
from docx.shared import Mm, Pt
from src.reconstruction import layout_fidelity as lf


def grid_fixture():
    # Padded detector bbox and inset cells, known visible straight rulings.
    image=np.full((300,400,3),245,np.uint8)
    xs=(50,180,350); ys=(60,100,147,200)
    for x in xs:
        image[60:201,x:x+2,:]=20
    for y in ys:
        image[y:y+2,50:352,:]=20
    cells=[]
    for r in range(3):
        for c in range(2):
            cells.append({"row":r,"col":c,"rowspan":1,"colspan":1,
                          "coordinate":[xs[c]+3,ys[r]+3,xs[c+1]-3,ys[r+1]-3],
                          "text":f"{r}:{c}"})
    structure={"rows":3,"cols":2,"mode":"bordered","span_reliable":True,"cells":cells}
    bbox=[42,50,358,210]
    doc=Document(); section=doc.sections[0]
    section.page_width=Pt(400);section.page_height=Pt(300)
    section.left_margin=section.right_margin=Pt(40)
    section.top_margin=section.bottom_margin=Pt(20)
    doc.add_paragraph("Trước bảng")
    t=doc.add_table(rows=3,cols=2)
    t.autofit=False
    for c,w in zip(t.columns,(136,180)):
        c.width=Pt(w)
    for r in range(3):
        t.rows[r].height=Pt(52)
        t.rows[r].height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST
        for c,w in enumerate((136,180)):
            t.cell(r,c).width=Pt(w)
            t.cell(r,c).text=f"{r}:{c}"
    doc.add_paragraph("Sau bảng")
    data={"width_px":400,"height_px":300,"items":[]}
    records=[{"kind":"table","bbox":bbox}]
    geo={"enabled":True,"sx_pt":1,"sy_pt":1}
    return doc,image,data,records,geo,[{"coordinate":bbox,"table":structure}]


class V23GridTests(unittest.TestCase):
    def test_confirmed_rulings_and_native_grid(self):
        doc,im,layout,records,geo,tables=grid_fixture()
        result,report=lf.apply_layout_fidelity_safe(doc,im,layout,records,geo,tables)
        self.assertEqual(len(report["changes"]),1)
        self.assertNotIn("error",report)
        t=result.tables[0]
        self.assertEqual(t.cell(1,1).text,"1:1")
        self.assertEqual(len(t.rows),3)
        self.assertEqual(len(t.columns),2)
        self.assertTrue(all(r.height_rule==WD_ROW_HEIGHT_RULE.AT_LEAST for r in t.rows))
        self.assertLess(t.rows[0].height.pt,42)
        self.assertAlmostEqual(t.columns[0].width.pt,130,delta=2)
        self.assertNotIn("w:txbxContent",result.element.xml)
        self.assertNotIn("w:framePr",result.element.xml)
        self.assertEqual(doc.tables[0].rows[0].height.pt,52)

    def test_unreliable_grid_falls_back(self):
        doc,im,layout,records,geo,tables=grid_fixture()
        for modifier in ("blank","span","geometry","shape"):
            with self.subTest(modifier=modifier):
                doc,im,layout,records,geo,tables=grid_fixture()
                if modifier=="blank": im[:]=255
                elif modifier=="span": tables[0]["table"]["span_reliable"]=False
                elif modifier=="geometry": geo["enabled"]=False
                else: records.append({"kind":"table","bbox":[2,2,10,10]})
                result,report=lf.apply_layout_fidelity_safe(doc,im,layout,records,geo,tables)
                self.assertIs(result,doc)
                self.assertEqual(report["changes"],[])
                self.assertEqual(doc.tables[0].rows[0].height.pt,52)

    def test_transaction_on_unexpected_failure(self):
        doc,im,layout,records,geo,tables=grid_fixture()
        def bad(candidate,*args):
            candidate.tables[0].cell(0,0).text="CORRUPTED"
            raise RuntimeError("test fault")
        with patch.object(lf,"apply_layout_fidelity",side_effect=bad):
            result,report=lf.apply_layout_fidelity_safe(doc,im,layout,records,geo,tables)
        self.assertIs(result,doc)
        self.assertIn("test fault",report["error"])
        self.assertEqual(doc.tables[0].cell(0,0).text,"0:0")

    def test_merged_cell_and_continuation_preserved(self):
        doc,im,layout,records,geo,tables=grid_fixture()
        t=doc.tables[0]
        t.cell(0,0).merge(t.cell(1,0)).text="Gộp"
        cells=tables[0]["table"]["cells"]
        # Leave actual ruling visible in right column only.
        im[100:102,50:180]=245
        cells[0]["rowspan"]=2
        cells[0]["coordinate"][3]=144
        cells[:]=[c for c in cells if (c["row"],c["col"])!=(1,0)]
        result,report=lf.apply_layout_fidelity_safe(doc,im,layout,records,geo,tables)
        self.assertEqual(len(report["changes"]),1,report)
        self.assertEqual(result.tables[0].cell(1,0).text,"Gộp")
        self.assertEqual(result.tables[0].cell(1,1).text,"1:1")
        self.assertEqual(result.element.xml.count("w:vMerge"),doc.element.xml.count("w:vMerge"))

    def test_reject_nonvisible_ruling(self):
        _,im,_,records,_,tables=grid_fixture()
        im[100:102,:,:]=245
        self.assertIsNone(lf.confirmed_grid(lf.gray_image(im),records[0]["bbox"],tables[0]["table"]))


class V23ColumnTests(unittest.TestCase):
    def test_columns_keep_existing_text_and_break_only_separator_runs(self):
        if lf._font("Times New Roman") is None:
            self.skipTest("No local font metrics")
        # Draw tight synthetic dark line patterns with controlled extent;
        # exact OCR text is supplied, as it is in the application.
        doc=Document(); sec=doc.sections[0]
        sec.page_width=Pt(520);sec.page_height=Pt(360)
        sec.left_margin=sec.right_margin=Pt(20)
        table=doc.add_table(rows=1,cols=2);table.autofit=False
        image=np.full((360,520,3),255,np.uint8); items=[]
        strings=["A moderate length source line","Another complete source line",
                 "Text in separate column regions"]
        for index,cell in enumerate(table.rows[0].cells):
            table.columns[index].width=Pt(240);cell.width=Pt(240)
            p=cell.paragraphs[0]
            p.paragraph_format.left_indent=Pt(5)
            p.paragraph_format.right_indent=Pt(4)
            p.paragraph_format.first_line_indent=Pt(0)
            for i,text in enumerate(strings):
                if i:p.add_run(" ").font.size=Pt(13)
                p.add_run(text).font.size=Pt(13)
                x=25+index*240;y=70+i*17
                width=round(lf._units(text,"Times New Roman")*13)
                image[y:y+10,x:x+width:3]=0
                items.append({"kind":"line","bbox":[x-1,y-1,x+width+1,y+11],
                              "blocks":[{"kind":"text","label":"text","text":text}]})
        records=[{"kind":"body_columns","bbox":[24,69,495,116],"gutter":260,"columns":[3,3]}]
        layout={"width_px":520,"height_px":360,"items":items}
        geom={"enabled":True,"sx_pt":1,"sy_pt":1}
        out,report=lf.apply_layout_fidelity_safe(doc,image,layout,records,geom,[])
        self.assertEqual(len(report["changes"]),1,report)
        for c in out.tables[0].rows[0].cells:
            self.assertEqual(c.paragraphs[0].text,"\n".join(strings))
            self.assertEqual(c.paragraphs[0].paragraph_format.line_spacing_rule,WD_LINE_SPACING.AT_LEAST)
        self.assertEqual(doc.tables[0].cell(0,0).text," ".join(strings))


if __name__=="__main__":
    unittest.main()
