"""V20 crash regression tests (no Paddle, VietOCR, Tk display, or weights)."""
import ast
from contextlib import nullcontext, redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import time
import traceback
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from src.core.pipeline_safety import valid_bbox, inset_cell_bbox, write_debug_json, run_diagnostic
from src.core.residual_recovery import residual_candidates
from src.core.table_structure import BorderedTableAnalyzer
from src.core.layout_cleanup import effective_label

ROOT = Path(__file__).resolve().parents[1]


def load_functions(relative_path, names, namespace, class_name=None):
    """Execute actual source definitions, bypassing heavyweight model/GUI imports."""
    tree = ast.parse((ROOT / relative_path).read_text(encoding="utf-8"))
    body = tree.body
    if class_name:
        body = next(n.body for n in body if isinstance(n, ast.ClassDef) and n.name == class_name)
    nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ROOT / relative_path), "exec"), namespace)
    return namespace


class RuntimeSafetyTests(unittest.TestCase):
    def test_numpy_json_types(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            write_debug_json(path, {"bbox": [np.intc(7), np.int32(8), np.int64(9)],
                                   "array": np.array([1, 2]), "score": np.float32(.5),
                                   "flag": np.bool_(True)})
            result = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(result, {"bbox": [7,8,9], "array": [1,2], "score":.5,"flag":True})
            self.assertTrue(all(type(v) is int for v in result["bbox"]))

    def test_residual_candidate_bbox_native_ints(self):
        img = np.full((100, 260, 3), 255, dtype=np.uint8)
        cv2.putText(img, "ABC DEF", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1)
        boxes = [{"coordinate": [10,5,120,25], "text": "reference", "label":"text","sub_label":"text_line_1"}]
        candidates, report = residual_candidates(img, boxes)
        self.assertTrue(candidates, "Synthetic residual text should exercise recovery")
        self.assertTrue(all(type(v) is int for bb in candidates for v in bb))
        json.dumps({"boxes": candidates, "report": report})

    def test_narrow_cells_padding(self):
        analyzer = BorderedTableAnalyzer(padding=3)
        cell = analyzer._cell(0, 0, 1, 1, [10, 14], [20, 22])
        self.assertEqual(cell.bbox, (11,20,13,22))
        self.assertEqual(inset_cell_bbox(0,0,1,1,3), (0,0,1,1))
        self.assertEqual(inset_cell_bbox(0,0,20,15,3), (3,3,17,12))
        with self.assertRaises(ValueError):
            inset_cell_bbox(0,0,0,10,3)

    def test_valid_bbox_clips_but_never_swaps(self):
        self.assertEqual(valid_bbox([-5,2,30,25],20,20), [0,2,20,20])
        for bbox in ([19,3,10,7], [2,10,5,1], [1,1,1,2], [30,1,40,2],
                     [0,0,float("nan"),4], None, [1,2,3]):
            self.assertIsNone(valid_bbox(bbox,20,20))

    def test_diagnostic_failure_does_not_raise(self):
        def invalid():
            raise ValueError("forced failure")
        with redirect_stdout(io.StringIO()) as log:
            self.assertIsNone(run_diagnostic("preview", invalid))
        self.assertIn("[DEBUG WARNING]", log.getvalue())
        self.assertIn("forced failure", log.getvalue())

    def test_actual_draw_functions_with_inverted_boxes(self):
        ns = load_functions("main.py", {"get_font", "_bbox_nearly_equal", "draw_result", "save_table_preview"},
            {"cv2": cv2,"np":np,"Image":Image,"ImageDraw":ImageDraw,"ImageFont":ImageFont,
             "valid_bbox":valid_bbox,"effective_label":effective_label,"TEXT_LABELS":{"text"}})
        img = np.full((100,200,3),255,np.uint8)
        table = {"rows":1,"cols":2,"mode":"bordered","cells":[
            {"row":0,"col":0,"rowspan":1,"colspan":1,"coordinate":[85,30,82,50],"text":"Keep text"},
            {"row":0,"col":1,"rowspan":1,"colspan":1,"coordinate":[100,30,120,50],"text":"Valid"}]}
        boxes = [{"coordinate":[1,1,40,20],"label":"text","text":"Line",
                  "segments":[{"coordinate":[10,5,5,6],"type":"text"}]},
                 {"coordinate":[10,25,190,90],"label":"table","table":table},
                 {"coordinate":[55,10,44,20],"label":"text","text":"Bad bbox"}]
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as log:
            p = Path(tmp)
            ns["draw_result"](img, boxes, p / "visualized.jpg")
            ns["save_table_preview"](img, boxes[1]["coordinate"], table, p / "table.jpg")
            for name in ("visualized.jpg","table.jpg"):
                with Image.open(p / name) as preview:
                    self.assertGreater(preview.width, 0)
            self.assertIn("invalid cell bbox", log.getvalue())
            self.assertEqual(table["cells"][0]["text"], "Keep text")

    def test_actual_worker_failure_and_next_image(self):
        ns = load_functions("app_gui/main_window.py", {"_process_worker"}, {
            "Path":Path,"time":time,"deepcopy":deepcopy,"traceback":traceback,
            "TeeLineWriter":lambda *a, **k: None,"RedirectedOutput":lambda _: nullcontext(),
        }, class_name="MainWindow")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [root / "bad.png", root / "good.png"]
            for f in files: f.touch()
            events, history = [], []
            def process(image_path, out_dir, **kwargs):
                if image_path == files[0]:
                    raise TypeError("Object of type intc is not JSON serializable")
                return out_dir / "good.docx"
            worker = SimpleNamespace(files=files, _run_output_root=root / "out", _session_log=None,
                _on_raw_log=lambda *_: None, _run_use_ai=False, _run_preprocess_overrides={},
                _run_preprocess_settings={"mode":"off"},
                model_manager=SimpleNamespace(configure_ai=lambda **_:None, process_image=process),
                _post=lambda *a:events.append(a), _record_conversion_history=lambda *a:history.append(a),
                _completed_preprocess_label=lambda *_:"Tắt")
            with redirect_stdout(io.StringIO()) as log:
                ns["_process_worker"](worker)
            self.assertEqual(events[-1], ("finished",1,[(files[0],"Object of type intc is not JSON serializable")]))
            self.assertEqual([h[1] for h in history], ["Lỗi", "Hoàn tất"])
            self.assertTrue(all(h[3] >= 0 for h in history))
            self.assertIn("TypeError",log.getvalue())
            self.assertNotIn("UnboundLocalError",log.getvalue())


if __name__ == "__main__":
    unittest.main()
