"""Independent fixtures: protect genuine content, prefer review over guessing."""
from __future__ import annotations
import unittest
import ast
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import tempfile
import cv2
import numpy as np
from PIL import Image, ImageDraw
from src.core.ocr_reliability import choose_verified, OCRReliability
from src.core.structural_safety import (
    filter_background_visuals, inline_measurement_like, merge_same_region_fragments, formula_syntax_warnings
)
from src.reconstruction.layout_builder import CoordinateLayoutBuilder

def box(b, label="image"):
    return {"coordinate":b,"label":label,"normalized_label":label}
def bright_page():
    rng=np.random.default_rng(101)
    canvas=np.tile(np.linspace(239,182,640),(800,1))
    return np.clip(canvas+rng.normal(0,1.2,canvas.shape),0,255).astype(np.uint8)

class VisualTests(unittest.TestCase):
    def test_shadow_at_edge_removed_but_small_image_retained(self):
        im=bright_page(); bg=box([0,400,640,800]); small=box([0,0,90,90])
        out,removed=filter_background_visuals(im,[bg,small])
        self.assertEqual(out,[small]);self.assertEqual(len(removed),1)
    def test_genuine_small_ink_inside_large_crop_not_removed(self):
        for ink in [(270,550,312,587),(4,550,20,575)]:
            im=bright_page();x,y,X,Y=ink
            cv2.line(im,(x,y),(X,Y),130,2)
            shape=box([0,400,640,800])
            self.assertEqual(filter_background_visuals(im,[shape])[0],[shape])
    def test_seal_chart_caption_and_interior_are_protected(self):
        im=bright_page()
        for label in ("seal","chart","flowchart","figure"):
            b=box([0,400,640,800],label)
            self.assertEqual(filter_background_visuals(im,[b])[0],[b])
        b=box([0,200,640,800]);cap=box([40,170,400,195],"figure_title")
        self.assertEqual(filter_background_visuals(im,[b,cap])[0],[b,cap])
        b=box([40,250,600,750])
        self.assertEqual(filter_background_visuals(im,[b])[0],[b])
    def test_coloured_design_and_faint_diagram_kept(self):
        base=bright_page(); im=np.repeat(base[:,:,None],3,axis=2)
        im[500:560,220:300] = (200,205,237)
        b=box([0,400,640,800])
        self.assertEqual(filter_background_visuals(im,[b])[0],[b])
        im=bright_page();cv2.rectangle(im,(90,520),(500,720),176,2)
        self.assertEqual(filter_background_visuals(im,[b])[0],[b])

class MathTests(unittest.TestCase):
    def test_weak_measurement_inside_prose(self):
        line=[0,100,700,130]; bb=[280,100,410,130]
        for val in (r"12\pm0.06",r"\pm 0.03",r"m\hat{\ a}\pm1.2"):
            self.assertTrue(inline_measurement_like(val,bb,line),val)
    def test_real_expressions_protected(self):
        line=[0,100,700,130]; bb=[280,100,410,130]
        for val in (r"x=12\pm0.06",r"x\pm y",r"\hat{x}\pm 2",r"a^2\pm3",r"ab\pm2",r"\frac{x}{2}\pm 4",r"\sqrt{x}\pm 1"):
            self.assertFalse(inline_measurement_like(val,bb,line),val)
        self.assertFalse(inline_measurement_like(r"12\pm0.06",[0,100,410,130],line))
    def test_formula_syntax_review_does_not_rewrite(self):
        self.assertIn("possible_bare_control_word",formula_syntax_warnings(r"a=(left y_2-y_1)/t"))
        self.assertIn("unbalanced_braces",formula_syntax_warnings(r"\frac{x}{y"))
        self.assertEqual(formula_syntax_warnings(r"\left(\frac{x}{y}\right)"),[])
    def test_no_rejection_based_on_specific_word_or_number(self):
        self.assertTrue(inline_measurement_like(r"\pm 32,781",[290,0,430,30],[0,0,790,30]))

class PipelineRoutingTests(unittest.TestCase):
    def load_mixed(self, latex):
        path=Path(__file__).resolve().parents[1]/"main.py"
        tree=ast.parse(path.read_text(encoding="utf-8"))
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="read_mixed_line")
        ns={"formula_box_is_substantial":lambda *a:True,"formula_box_has_script_geometry":lambda *a:False,
            "expand_bbox":lambda bbox,*a,**k:bbox,"recognize_formula_cached":lambda **k:latex,
            "formula_latex_is_plausible":lambda x:True,"_formula_output_suspicious":lambda x:False,
            "refine_formula_candidate_by_structure":lambda a,b,c:[c],
            "merge_formula_boxes_for_line":lambda a,b,c:c,"has_ink":lambda *a,**k:True,
            "tight_ink_bbox":lambda a,b,**k:b,"should_ocr_text_fragment":lambda *a,**k:True,
            "plausible_fragment_text":lambda *a,**k:True}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),ns)
        return ns["read_mixed_line"]
    def test_inline_measurement_full_untouched_crop(self):
        reader=SimpleNamespace(read_line=lambda *a:"The measured tolerance is plus or minus two units")
        line=[0,0,700,30]; bb=[260,0,380,30]
        mixed=self.load_mixed(r"\pm 2")(np.zeros((100,700,3),dtype=np.uint8),line,reader,None,[bb])
        self.assertEqual(len(mixed["segments"]),1)
        self.assertEqual(mixed["segments"][0]["type"],"text")
        self.assertEqual(mixed["segments"][0]["coordinate"],line)
        self.assertIn(bb,mixed["rejected_formula_boxes"])
    def test_empty_full_line_preserves_math_candidate(self):
        reader=SimpleNamespace(read_line=lambda *a:"",read_fragment=lambda *a,**k:"other text")
        line=[0,0,700,30]; bb=[260,0,380,30]
        mixed=self.load_mixed(r"\pm 2")(np.zeros((100,700,3),dtype=np.uint8),line,reader,None,[bb])
        self.assertTrue(any(s["type"]=="formula" for s in mixed["segments"]))
        self.assertNotIn(bb,mixed["rejected_formula_boxes"])

class ReliabilityTests(unittest.TestCase):
    def reads(self, text, confidence=.95):
        return [(text, confidence)] * 3

    def test_low_confidence_single_digit_consensus(self):
        self.assertEqual(choose_verified("138,20",self.reads("139,20"),.62)[0],"139,20")

    def test_id_separator_consensus(self):
        self.assertEqual(choose_verified("AX.742", self.reads("AX-742"),.63)[0],"AX-742")

    def test_high_confidence_base_or_missing_confidence_kept(self):
        for p in (None,.89,float("nan")):
            self.assertEqual(choose_verified("38.94",self.reads("38.95"),p)[0],"38.94")

    def test_conflicting_or_low_confidence_views_rejected(self):
        for reads in ([("25.20",.99),("25.20",.99),("29.20",.99)],
                      [("25.20",.99),("25.20",.99),("25.20",.65)],
                      [("25.20",.99),("25.20",.99)]):
            self.assertEqual(choose_verified("25.21",reads,.60)[0],"25.21")

    def test_no_added_or_dropped_digits(self):
        for value in ("123","12345","1344","1215","12A4"):
            self.assertEqual(choose_verified("1234",self.reads(value),.60)[0],"1234")

    def test_prose_and_spacing_preserved(self):
        base="Nhiệt độ  25,3 hôm nay."
        self.assertEqual(choose_verified(base,self.reads("Nhiệt độ 25,4 hôm nay."),.6)[0],"Nhiệt độ  25,4 hôm nay.")
        self.assertEqual(choose_verified(base,self.reads("Nhiệt dộ 25,4 hôm nay."),.6)[0],base)

    def test_no_guessed_missing_symbol(self):
        self.assertEqual(choose_verified("19 ?F",self.reads("19 4F"),.6)[0],"19 ?F")

    def test_no_retries_for_confident_or_nontechnical_text(self):
        v=OCRReliability()
        crop=np.full((40,90),255,np.uint8)
        def retry(): raise AssertionError("unexpected retry")
        self.assertEqual(v.verify(crop,"38.94",retry=retry,base_probability=.91),"38.94")
        self.assertEqual(v.verify(crop,"Văn bản",retry=retry,base_probability=.61),"Văn bản")
        self.assertEqual(v.events[0]["decision"],"retain_confident_baseline")
        self.assertEqual(len(v.events),1)

    def test_same_predictor_callback_and_error_fallback(self):
        v=OCRReliability()
        crop=np.full((40,90),255,np.uint8)
        self.assertEqual(v.verify(crop,"38.94",retry=lambda:self.reads("38.95"),base_probability=.61),"38.95")
        self.assertEqual(v.events[0]["decision"],"same_model_consensus")
        self.assertEqual(v.verify(crop,"38.94",retry=lambda:(_ for _ in ()).throw(RuntimeError()),base_probability=.61),"38.94")
        self.assertEqual(v.events[1]["decision"],"verification_error")
        v.reset()
        self.assertEqual(v.events,[])

    def test_no_external_ocr_execution(self):
        source=Path(__file__).resolve().parents[1]/"src/core/ocr_reliability.py"
        module=ast.parse(source.read_text(encoding="utf-8"))
        names={alias.name for node in ast.walk(module) if isinstance(node,ast.Import) for alias in node.names}
        self.assertFalse(names.intersection({"subprocess","shutil","requests","os"}))

class RowTests(unittest.TestCase):
    def test_same_row_requires_spanning_neighbor(self):
        ref=[10,40,700,64]; left=[10,80,302,105]; right=[310,79,690,105]
        out,events=merge_same_region_fragments([ref,right,left])
        self.assertEqual(out,[ref,[10,79,690,105]])
        self.assertEqual(events[0]["fallback"],[left,right])
    def test_staggered_tight_columns_are_not_merged(self):
        lines=[[10,20,301,42],[310,21,600,43],[10,60,298,82],[310,60,601,81]]
        self.assertEqual(merge_same_region_fragments(lines),(lines,[]))
    def test_distinct_rows_or_large_gutter_never_join(self):
        for q in ([370,80,690,105],[310,102,690,125]):
            lines=[[10,40,700,64],[10,80,302,105],q]
            self.assertEqual(merge_same_region_fragments(lines),(lines,[]))
    def test_builder_same_parent_fragment_preserves_tokens(self):
        def row(bb,text):
            return dict(label="text",normalized_label="text",coordinate=bb,region_id=3,
                        sub_label="text_line_1",segments=[dict(type="text",coordinate=bb,text=text)],text=text)
        boxes=[row([10,40,700,64],"Opening text across the whole width"),row([310,79,690,105],"right side"),row([10,80,302,105],"left side")]
        a=CoordinateLayoutBuilder().build(boxes,730,1000)
        self.assertEqual(len(a.items),2)
        self.assertEqual([b.text for b in a.items[1].line.blocks],["left side","right side"])

if __name__=="__main__": unittest.main()
