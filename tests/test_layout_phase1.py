import json
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np

from src.core.layout_cleanup import effective_label, merge_multiscale_recovery
from src.core.layout_engine import sanitize_boxes, refine_layout, conflicting_visual_owner
from src.core.layout_multiscale import predict_layout_multiscale
from src.core.residual_recovery import residual_candidates, recover_unassigned_text_lines
from src.preprocessing.document import DocumentPreprocessor, detect_document_quad_detailed
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from docx import Document

def box(label, coords, source="full", **extra):
    return {"label":label,"coordinate":coords,"score":.95,"detect_source":source,**extra}

class LayoutPhase1(unittest.TestCase):
    def test_visual_labels_and_owned_line(self):
        visual=box("seal",[100,100,300,300])
        self.assertEqual(effective_label(visual),"image")
        self.assertEqual(effective_label(box("header_image",[0,0,30,30])),"image")
        self.assertEqual(effective_label(box("caption",[0,0,30,30])),"vision_title")
        self.assertIs(conflicting_visual_owner([120,140,280,170],[visual]),visual)
        self.assertIsNone(conflicting_visual_owner([250,280,450,320],[visual]))

    def test_clip_invalid(self):
        good,bad=sanitize_boxes([box("text",[-10,-20,110,120]),box("text",[20,20,10,10]),
                                box("text",[1,float("nan"),2,3])],(100,100,3))
        self.assertEqual(good[0]["coordinate"],[0,0,100,100])
        self.assertEqual(len(bad),2)

    def test_tile_text_inside_seal_and_visual_duplicate(self):
        refined,report=refine_layout([box("seal",[20,20,200,200]),
          box("text",[40,40,170,65],"tile"),box("image",[22,22,198,198],"tile"),
          box("text",[220,40,340,65],"tile")],(400,400,3))
        self.assertEqual(len(refined),2)
        self.assertEqual(sorted(r["reason"] for r in report["tile_removed"]),
                         ["tile_duplicate_visual","tile_text_owned_by_visual"])

    def test_table_child_text_remains_available(self):
        refined,_=refine_layout([box("table",[10,10,260,200]),box("text",[30,30,180,60],"tile")],(300,300,3))
        self.assertEqual(len(refined),2)

    def test_clipped_visible_page(self):
        a=np.full((600,400,3),40,np.uint8)
        cv2.fillConvexPoly(a,np.int32([[0,35],[399,20],[399,560],[0,530]]),(215,215,215))
        cv2.putText(a,"Text", (35,170),cv2.FONT_HERSHEY_SIMPLEX,1,(40,40,40),2)
        result=detect_document_quad_detailed(a)
        self.assertTrue(result.crop_only)
        self.assertFalse(result.should_warp)
        pre=DocumentPreprocessor({"resize":False,"sharpen":False,"clahe":False,"illumination":False}).process(a)
        self.assertLess(pre.image.shape[0],590)
        self.assertIn("perspective_visible_crop",pre.info["steps"])

    def test_blank_page_no_crop(self):
        a=np.full((600,400,3),255,np.uint8)
        self.assertIsNone(detect_document_quad_detailed(a).points)

    def test_residual_recovery_can_never_ocr_inside_visual(self):
        image=np.full((400,650,3),255,np.uint8)
        for label,x,y in [("Known",30,85),("SealText",30,170),("Missing",400,170)]:
            cv2.putText(image,label,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),2)
        final=[box("text",[20,60,150,92],sub_label="text_line_1",text="Known"),
               box("seal",[0,120,230,210])]
        candidates,_=residual_candidates(image,final,final)
        self.assertTrue(candidates)
        self.assertTrue(all(c[0]>230 for c in candidates),candidates)
        class Reader:
            def read_line_with_confidence(self,img,bbox): return "Missing",.95
        report={}
        result=recover_unassigned_text_lines(image,final,Reader(),final,report)
        self.assertTrue(result)
        self.assertEqual(result[0]["text"],"Missing")
        self.assertEqual(report["accepted_count"],len(result))

    def test_residual_low_confidence_is_logged_not_exported(self):
        image=np.full((400,650,3),255,np.uint8)
        cv2.putText(image,"Known",(30,85),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),2)
        cv2.putText(image,"Missing",(400,170),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),2)
        final=[box("text",[20,60,150,92],sub_label="text_line_1",text="Known")]
        class Reader:
            def read_line_with_confidence(self,*args): return "Invalid",.2
        report={}
        self.assertEqual(recover_unassigned_text_lines(image,final,Reader(),final,report),[])
        self.assertTrue(report["decisions"])
        self.assertEqual(report["decisions"][0]["reason"],"low_or_unknown_confidence")

    def test_full_and_tile_pass_contract(self):
        a=np.full((300,400,3),255,np.uint8)
        class Fake:
            def __init__(self): self.calls=0
            def predict(self, path, **kwargs):
                self.calls+=1
                return [{"boxes":[{"label":"text","coordinate":[5,8,40,22],"score":.9}]}]
        with tempfile.TemporaryDirectory() as tmp:
            model=Fake()
            got=predict_layout_multiscale(model,a,tmp,save_debug_tiles=False)
            self.assertEqual(model.calls,5)
            self.assertEqual(len(got),5)
            self.assertGreater(got[-1]["coordinate"][0],100)
            self.assertTrue((Path(tmp)/"layout_multiscale"/"multiscale_report.json").exists())

    def test_docx_header_and_footer_real_tables_without_frames(self):
        def textline(label,coords,text):
            return box(label,coords,sub_label=label+"_line_1",text=text,
                       segments=[{"type":"text","coordinate":coords,"text":text}])
        boxes=[
            textline("doc_title",[70,70,290,96],"CO QUAN"),
            textline("doc_title",[440,70,910,96],"QUOC HIEU"),
            textline("text",[70,107,290,130],"So van ban"),
            textline("text",[510,107,870,130],"Tieu ngu"),
            textline("text",[100,320,900,350],"Body line one."),
            textline("text",[100,360,905,390],"Body line two."),
            textline("text",[100,400,880,430],"Body line three."),
            textline("text",[80,810,340,837],"Noi nhan"),
            textline("text",[80,847,360,875],"Luu"),
            textline("text",[580,810,870,837],"Chuc danh"),
            box("seal",[550,845,880,1000]),
        ]
        image=np.full((1400,1000,3),255,np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"test.docx"
            rebuilder=AbsoluteDocxRebuilder(RebuildConfig(formula_mode="linear"))
            rebuilder.build(image,boxes,target)
            doc=Document(target)
            self.assertEqual(len(doc.tables),2)
            self.assertEqual(len(doc.inline_shapes),1)
            self.assertIn("Noi nhan",doc.tables[-1].cell(0,0).text)
            self.assertIn("Chuc danh",doc.tables[-1].cell(0,1).text)
            self.assertNotIn("w:framePr",doc.element.xml)
            self.assertEqual(len(rebuilder.render_order),len(boxes))

if __name__=="__main__":
    unittest.main()
