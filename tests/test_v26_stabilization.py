from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy
import sys
import unittest
import cv2
import numpy as np
from docx import Document
from src.core.output_safety import atomic_docx_save, inspect_docx, require_fresh_target, reserve_output_dir, write_image, validate_table_grid
from app_gui.model_manager import ModelManager, ModelBundle
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from v26_stability import paired_screen

class OutputTests(unittest.TestCase):
    def test_unique_name_even_existing_file(self):
        with TemporaryDirectory() as t:
            p=Path(t)
            (p/"Báo cáo").mkdir()
            (p/"Báo cáo_2").write_text("old")
            self.assertEqual(reserve_output_dir(p,"Báo cáo").name,"Báo cáo_3")
            self.assertEqual(reserve_output_dir(p,"Báo cáo").name,"Báo cáo_4")

    def test_atomic_failure_preserves_previous(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"file.docx"
            doc=Document();doc.add_paragraph("Original")
            atomic_docx_save(doc,p); old=p.read_bytes()
            def fail(path):
                Path(path).write_bytes(b"partial")
                raise OSError("forced write failure")
            with self.assertRaises(OSError):
                atomic_docx_save(SimpleNamespace(save=fail),p)
            self.assertEqual(p.read_bytes(),old)
            self.assertEqual(list(Path(t).iterdir()),[p])

    def test_blank_and_corrupt_not_published(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"empty.docx"
            with self.assertRaises(ValueError): atomic_docx_save(Document(),p)
            self.assertFalse(p.exists())
            with self.assertRaises(Exception):
                atomic_docx_save(SimpleNamespace(save=lambda path:Path(path).write_bytes(b"bad")),p)
            self.assertFalse(p.exists())

    def test_image_only_and_table_only_valid(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"a.docx";im=Path(t)/"hình.png"
            write_image(im,np.zeros((60,80,3),np.uint8))
            doc=Document();doc.add_picture(str(im));atomic_docx_save(doc,p)
            self.assertEqual(inspect_docx(p)["drawings"],1)
            doc=Document();doc.add_table(rows=1,cols=1);atomic_docx_save(doc,p)
            self.assertEqual(inspect_docx(p)["tables"],1)

    def test_unicode_image_roundtrip(self):
        with TemporaryDirectory() as t:
            p=Path(t)/"ảnh chụp_日本.png"
            im=np.arange(35,dtype=np.uint8).reshape(5,7)
            write_image(p,im)
            self.assertTrue(np.array_equal(cv2.imdecode(np.frombuffer(p.read_bytes(),np.uint8),0),im))

    def test_grid_merged_valid_and_invalid_overlap(self):
        grid=dict(rows=2,cols=2,cells=[dict(row=0,col=0,rowspan=2,colspan=1),
            dict(row=0,col=1,rowspan=1,colspan=1),dict(row=1,col=1,rowspan=1,colspan=1)])
        validate_table_grid(grid)
        grid["cells"][1]["rowspan"]=2
        with self.assertRaises(ValueError):validate_table_grid(grid)

    def test_grid_hole_rejected(self):
        with self.assertRaises(ValueError):
            validate_table_grid(dict(rows=2,cols=2,cells=[dict(row=0,col=0,rowspan=1,colspan=1)]))

    def test_manager_never_returns_other_file(self):
        with TemporaryDirectory() as t:
            p=Path(t); doc=Document();doc.add_paragraph("Unrelated");doc.save(p/"other.docx")
            manager=ModelManager(p)
            manager.bundle=ModelBundle(SimpleNamespace(process_single_image=lambda *args:None),None,None,None,None,None)
            with self.assertRaises(RuntimeError): manager.process_image(p/"target.png",p)
            self.assertTrue((p/"other.docx").exists())

    def test_manager_protects_old_same_name(self):
        with TemporaryDirectory() as t:
            p=Path(t);doc=Document();doc.add_paragraph("Older");doc.save(p/"target.docx")
            manager=ModelManager(p)
            manager.bundle=ModelBundle(SimpleNamespace(process_single_image=lambda *args:self.fail("called")),None,None,None,None,None)
            with self.assertRaises(FileExistsError): manager.process_image(p/"target.png",p)

    def test_manager_accepts_exact_valid_output(self):
        with TemporaryDirectory() as t:
            p=Path(t);manager=ModelManager(p)
            def pipeline(*args):
                d=Document();d.add_paragraph("New");atomic_docx_save(d,p/"target.docx")
            manager.bundle=ModelBundle(SimpleNamespace(process_single_image=pipeline),None,None,None,None,None)
            self.assertEqual(manager.process_image(p/"target.png",p),p/"target.docx")

class GateTests(unittest.TestCase):
    def report(self):
        return dict(manifest_sha256="same",render_source="none",run_meta=dict(mode="actual_offline_ocr",preprocess="auto",models={"text":"same"},case_ids=["a","b"]),
                    samples=[dict(id=i,status="ok",word_token_recall=.9,table_shape_accuracy=1,docx_drawings=1,reference_visuals=1) for i in ("a","b")])
    def test_pair_does_not_hide_regression_in_average(self):
        a=self.report();b=copy.deepcopy(a)
        b["samples"][0]["word_token_recall"]=.8;b["samples"][1]["word_token_recall"]=1.
        r=paired_screen(a,b)
        self.assertEqual(r["cases_with_alerts"],1)
        self.assertEqual(r["unverified_cases"],2)
        self.assertEqual(r["decision"],"manual_review_required")
    def test_new_visual_loss_and_failed_run_block(self):
        a=self.report();b=copy.deepcopy(a)
        b["samples"][0]["docx_drawings"]=0;b["samples"][1]["status"]="error"
        self.assertEqual(paired_screen(a,b)["blocked_cases"],2)
    def test_incompatible_manifest_and_model_rejected(self):
        a=self.report();b=copy.deepcopy(a);b["manifest_sha256"]="different"
        with self.assertRaises(ValueError):paired_screen(a,b)
        b=copy.deepcopy(a);b["run_meta"]["models"]={"text":"new"}
        with self.assertRaises(ValueError):paired_screen(a,b)
    def test_order_oracle_mismatch_rejected(self):
        a=self.report();b=copy.deepcopy(a);b["samples"].reverse()
        with self.assertRaises(ValueError):paired_screen(a,b)
        a["run_meta"]["mode"]=b["run_meta"]["mode"]="oracle_reconstruction_only"
        with self.assertRaises(ValueError):paired_screen(a,b)
if __name__=="__main__":unittest.main()
