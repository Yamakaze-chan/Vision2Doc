"""V22 geometry and integration regressions; no model weights or OpenCV needed."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

from src.core.line_integrity import (
    repair_detached_bands, repair_tiled_rows, repair_cell_splits
)

ROOT = Path(__file__).resolve().parents[1]


def tile(bb, t, score=.8, label="text"):
    return {"label": label, "normalized_label": label, "coordinate": bb,
            "tile_bbox": t, "detect_source": "tile_r0_c0",
            "touches_internal_seam": True, "score": score}


def full(bb, label="text"):
    return {"label":label,"normalized_label":label,"coordinate":bb,"detect_source":"full","score":.9}


def glyph_row(im,x1,x2,y1,y2,step=13,width=7):
    """Simple separated glyph-like stems, independent of font/language."""
    for x in range(x1,x2,step):
        im[y1:y2,x:min(x+width,x2)] = 0


def load_actual(names,ns):
    tree=ast.parse((ROOT/"main.py").read_text(encoding="utf-8"))
    fs=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
    assert len(fs)==len(names)
    exec(compile(ast.Module(body=fs,type_ignores=[]),str(ROOT/"main.py"),"exec"),ns)
    return ns


class GeometryTests(unittest.TestCase):
    def test_detached_marks_join_with_original_pixels(self):
        im=np.full((72,240),255,np.uint8)
        glyph_row(im,15,220,25,47)
        for x in (17,69,121,173):
            im[19:22,x:x+4]=0
        lines=[[10,17,230,24],[10,24,230,50]]
        out,events=repair_detached_bands(im,lines)
        self.assertEqual(out,[[10,17,230,50]])
        self.assertEqual(events[0]["fallback"],[lines[1]])
        self.assertEqual(int((im[17:50,10:230]<190).sum()),
                         int((im[17:24,10:230]<190).sum()+(im[24:50,10:230]<190).sum()))

    def test_small_real_line_not_absorbed(self):
        im=np.full((72,240),255,np.uint8)
        glyph_row(im,15,220,25,47)
        glyph_row(im,15,220,15,23,step=7,width=4)
        lines=[[10,12,230,24],[10,24,230,50]]
        self.assertEqual(repair_detached_bands(im,lines),(lines,[]))

    def test_real_short_centered_number_not_absorbed(self):
        im=np.full((72,240),255,np.uint8)
        glyph_row(im,15,220,25,47)
        im[14:22,110:114]=0
        lines=[[10,12,230,24],[10,24,230,50]]
        self.assertEqual(repair_detached_bands(im,lines),(lines,[]))

    def test_two_normal_rows_unchanged(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,15,220,12,32);glyph_row(im,15,220,45,65)
        lines=[[10,8,230,36],[10,42,230,68]]
        self.assertEqual(repair_detached_bands(im,lines),(lines,[]))

    def test_long_physical_line_continues_left_across_tile(self):
        im=np.full((600,440),255,np.uint8)
        glyph_row(im,30,405,42,62)
        a=[205,40,410,66]
        obj=tile(a,[205,0,440,600])
        out,events,fb=repair_tiled_rows(im,[obj],{1:[a]})
        self.assertLessEqual(out[1][0][0],30)
        self.assertEqual(out[1][0][2],410)
        self.assertEqual(events[0]["kind"],"tile_seam_extension")
        self.assertEqual(fb[(1,tuple(out[1][0]))],[a])

    def test_overlapping_tile_pieces_consolidated_before_ocr(self):
        im=np.full((600,420),255,np.uint8)
        glyph_row(im,35,380,40,62)
        l=[30,38,240,65]; r=[180,38,385,65]
        boxes=[tile(l,[0,0,240,600]),tile(r,[180,0,420,600])]
        out,events,fb=repair_tiled_rows(im,boxes,{1:[l],2:[r]})
        all_lines=[(reg,x) for reg,ls in out.items() for x in ls]
        self.assertEqual(len(all_lines),1)
        reg,line=all_lines[0]
        self.assertLessEqual(line[0],35);self.assertGreaterEqual(line[2],380)
        self.assertTrue(any(e["kind"]=="tile_duplicate_consolidation" for e in events))
        self.assertCountEqual(fb[(reg,tuple(line))],[l,r])

    def test_full_page_detection_keeps_coverage_over_clipped_tile(self):
        im=np.full((600,420),255,np.uint8)
        glyph_row(im,35,380,40,62)
        a=[30,38,385,65];b=[180,38,385,65]
        out,events,fb=repair_tiled_rows(im,[full(a),tile(b,[180,0,420,600],label="paragraph_title")],{1:[a],2:[b]})
        self.assertEqual(sum(map(len,out.values())),1)
        kept=next(row for ls in out.values() for row in ls)
        self.assertLessEqual(kept[0],35);self.assertGreaterEqual(kept[2],380)
        self.assertTrue(any(e["kind"]=="tile_duplicate_consolidation" for e in events))

    def test_gutter_preserved_even_with_seam_flag(self):
        im=np.full((600,440),255,np.uint8)
        glyph_row(im,20,170,40,60);glyph_row(im,230,415,40,60)
        a=[230,38,420,65]
        out,ev,_=repair_tiled_rows(im,[tile(a,[230,0,440,600])],{1:[a]})
        self.assertEqual(out,{1:[a]});self.assertEqual(ev,[])

    def test_disjoint_detected_column_not_absorbed(self):
        im=np.full((600,440),255,np.uint8)
        glyph_row(im,20,205,40,60);glyph_row(im,214,415,40,60)
        l=[18,38,206,65];r=[213,38,420,65]
        boxes=[full(l),tile(r,[213,0,440,600])]
        out,ev,_=repair_tiled_rows(im,boxes,{1:[l],2:[r]})
        self.assertEqual(out,{1:[l],2:[r]});self.assertEqual(ev,[])

    def test_table_and_formula_regions_not_crossed(self):
        im=np.full((600,440),255,np.uint8)
        glyph_row(im,20,415,40,60)
        a=[205,38,420,65]
        for label in ("table","image","formula","seal"):
            boxes=[tile(a,[205,0,440,600]),full([10,35,190,70],label)]
            out,ev,_=repair_tiled_rows(im,boxes,{1:[a]})
            self.assertEqual(out,{1:[a]});self.assertEqual(ev,[])
        out,ev,_=repair_tiled_rows(im,[tile(a,[205,0,440,600])],{1:[a]},[[10,35,190,70]])
        self.assertEqual(out,{1:[a]});self.assertEqual(ev,[])

    def test_unflagged_or_vertical_only_seam_unchanged(self):
        im=np.full((600,440),255,np.uint8)
        glyph_row(im,20,415,40,60)
        a=[205,38,420,65];t=tile(a,[205,0,440,600]);t["touches_internal_seam"]=False
        self.assertEqual(repair_tiled_rows(im,[t],{1:[a]})[0],{1:[a]})
        self.assertEqual(repair_tiled_rows(im,[tile(a,[0,38,440,600])],{1:[a]})[0],{1:[a]})

    def test_cell_strokes_across_cut(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,59,29,51,step=12,width=5)
        lines=[[24,27,210,40],[24,40,210,53]]
        out,events=repair_cell_splits(im,lines,[20,20,220,80])
        self.assertEqual(len(out),1);self.assertEqual(events[0]["kind"],"connected_cell_glyph")
        x,y,X,Y=out[0]
        self.assertTrue(x<=30<X and y<=29<51<=Y)
        self.assertLess(X-x,60)

    def test_multiline_cell_not_joined(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,59,28,36);glyph_row(im,30,59,44,53)
        lines=[[24,25,210,40],[24,40,210,57]]
        self.assertEqual(repair_cell_splits(im,lines,[20,20,220,80]),(lines,[]))

    def test_wide_text_cell_not_narrow_glyph_retry(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,205,29,51)
        lines=[[24,27,210,40],[24,40,210,53]]
        self.assertEqual(repair_cell_splits(im,lines,[20,20,220,80]),(lines,[]))

    def test_invalid_boxes_never_extend_cell(self):
        im=np.full((100,240),255,np.uint8)
        lines=[[24,27,210,40],[24,40,210,53]]
        self.assertEqual(repair_cell_splits(im,lines,[30,20,220,80]),(lines,[]))


class ActualIntegrationTests(unittest.TestCase):
    def make_ns(self,enabled=True):
        return load_actual({"prepare_text_line_plan","overlap_ratio","bbox_center_inside",
                            "has_ink","inset_bbox","read_cell","read_mixed_line",
                            "assign_formula_boxes_to_lines","retry_integrity_crop","_compose_segments_text"},{
            "np":np,"TEXT_LABELS":{"text","paragraph_title","doc_title"},
            "ENABLE_LINE_INTEGRITY":enabled,
            "effective_label":lambda box:box.get("normalized_label") or box["label"],
            "repair_merged_text_lines":lambda im,lines:(lines,[]),
            "repair_detached_bands":repair_detached_bands,"repair_tiled_rows":repair_tiled_rows,
            "repair_cell_splits":repair_cell_splits,"sparse_cell_crop":lambda *args:None,
            "merge_formula_boxes_for_line":lambda *args:[],
        })

    def test_main_plans_full_crop_once_before_ocr(self):
        im=np.full((600,420),255,np.uint8);glyph_row(im,35,380,40,62)
        l=[30,38,240,65];r=[180,38,385,65]
        boxes=[tile(l,[0,0,240,600]),tile(r,[180,0,420,600])]
        calls=[]
        def split(image,bbox):
            calls.append(bbox)
            return [bbox]
        ns=self.make_ns()
        plans,_,events,fb=ns["prepare_text_line_plan"](im,boxes,[],SimpleNamespace(split_block=split))
        self.assertEqual(calls,[l,r]); self.assertEqual(sum(map(len,plans.values())),1)
        self.assertTrue(fb);self.assertTrue(events)
        # A legacy coordinate mismatch or disabled config leaves originals.
        ns=self.make_ns(False)
        plans,_,events,_=ns["prepare_text_line_plan"](im,boxes,[],SimpleNamespace(split_block=split))
        self.assertEqual(plans,{1:[l],2:[r]});self.assertEqual(events,[])

    def test_optional_geometry_exception_keeps_baseline_plan(self):
        im=np.full((600,420),255,np.uint8);glyph_row(im,35,380,40,62)
        a=[30,38,385,65]
        ns=self.make_ns()
        def fail(*args):
            raise ValueError("test guard")
        ns["repair_tiled_rows"]=fail
        ns["repair_detached_bands"]=fail
        plan,_,events,_=ns["prepare_text_line_plan"](im,[full(a)],[],SimpleNamespace(split_block=lambda *args:[a]))
        self.assertEqual(plan,{1:[a]});self.assertEqual(events,[])

    def test_formula_near_detached_band_not_changed(self):
        im=np.full((72,240),255,np.uint8)
        glyph_row(im,15,220,25,47);im[19:22,17:21]=0
        ls=[[10,17,230,24],[10,24,230,50]]
        ns=self.make_ns()
        plan,_,events,_=ns["prepare_text_line_plan"](im,[full([10,17,230,50])],[[50,15,65,45]],
                      SimpleNamespace(split_block=lambda *args:ls))
        self.assertEqual(plan,{1:ls});self.assertEqual(events,[])

    def test_real_read_cell_calls_reader_once_on_joined_crop(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,59,29,51,step=12,width=5)
        ls=[[24,27,210,40],[24,40,210,53]]
        calls=[]
        ns=self.make_ns()
        result=ns["read_cell"](im,[20,20,220,80],SimpleNamespace(split_block=lambda *args:ls),
                  SimpleNamespace(read_line=lambda image,crop:(calls.append(crop) or "MODEL_OUTPUT")),None)
        self.assertEqual(len(calls),1)
        self.assertEqual(result["text"],"MODEL_OUTPUT")
        self.assertTrue(result["line_integrity"])

    def test_empty_cell_repair_retries_original_two_crops(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,59,29,51,step=12,width=5)
        ls=[[24,27,210,40],[24,40,210,53]]
        calls=[]
        def recognize(image,crop):
            calls.append(crop)
            return "" if len(calls)==1 else "OLD"
        ns=self.make_ns()
        result=ns["read_cell"](im,[20,20,220,80],SimpleNamespace(split_block=lambda *args:ls),
                  SimpleNamespace(read_line=recognize),None)
        self.assertEqual(calls[1:],ls)
        self.assertEqual(result["text"],"OLD\nOLD")
        self.assertTrue(result["line_integrity"][0]["fallback_used"])

    def test_empty_text_crop_retry_reads_original_pixels(self):
        im=np.full((100,240),255,np.uint8);glyph_row(im,20,210,30,50)
        ns=self.make_ns();calls=[]
        old=[[20,28,100,53],[100,28,212,53]]
        out=ns["retry_integrity_crop"](im,[20,28,212,53],old,
                  SimpleNamespace(read_line=lambda image,crop:(calls.append(crop) or "OLD")))
        self.assertEqual(calls,old);self.assertEqual(out["text"],"OLD OLD")

    def test_cell_feature_disabled_preserves_old_calls(self):
        im=np.full((100,240),255,np.uint8)
        glyph_row(im,30,59,29,51,step=12,width=5)
        ls=[[24,27,210,40],[24,40,210,53]];calls=[]
        ns=self.make_ns(False)
        result=ns["read_cell"](im,[20,20,220,80],SimpleNamespace(split_block=lambda *args:ls),
                  SimpleNamespace(read_line=lambda image,crop:(calls.append(crop) or "OLD")),None)
        self.assertEqual(calls,ls);self.assertNotIn("line_integrity",result)


if __name__=="__main__":
    unittest.main()
