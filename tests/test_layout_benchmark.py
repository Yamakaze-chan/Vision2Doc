"""Regression tests for scoring and corpus, no OCR weights required."""
import json
import sys
import tempfile
from pathlib import Path
import unittest
from docx import Document

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
from benchmark.score import (tokens,text_metrics,flatten_docx,table_metrics,select,
                             summarize,score_case,compare_reports,write_json,load_json)
from layout_benchmark import validate_case


class BenchmarkTests(unittest.TestCase):
    def test_vietnamese_normalization(self):
        self.assertEqual(tokens("Hồ SƠ"),tokens("HO\u0302\u0300 sơ"))
        self.assertNotEqual(tokens("Hồ sơ"),tokens("Ho so"))
        self.assertEqual(tokens("12 ± 0,5%"),["12","±","0",",","5","%"])

    def test_missing_and_duplicate_tokens(self):
        s=text_metrics("hồ sơ đầy đủ","hồ hồ sơ")
        self.assertEqual(s["token_recall"],.5)
        self.assertAlmostEqual(s["token_precision"],2/3)

    def test_reading_order(self):
        s=text_metrics("alpha beta gamma delta","gamma delta alpha beta")
        self.assertEqual(s["token_recall"],1)
        self.assertLess(s["ordered_token_recall"],1)

    def test_docx_merges_and_breaks(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"x.docx"
            doc=Document(); doc.add_paragraph("Trước bảng")
            table=doc.add_table(rows=3,cols=2)
            table.cell(0,0).merge(table.cell(0,1)).text="Tiêu đề"
            table.cell(1,0).merge(table.cell(2,0)).text="Kiểm tra"
            table.cell(1,1).text="Dòng một\nDòng hai"
            table.cell(2,1).text="Đã xong"
            doc.add_paragraph("Sau bảng"); doc.save(path)
            result=flatten_docx(path)
            expected={"rows":3,"cols":2,"cells":[
                {"row":0,"col":0,"rowspan":1,"colspan":2,"text":"Tiêu đề"},
                {"row":1,"col":0,"rowspan":2,"colspan":1,"text":"Kiểm tra"},
                {"row":1,"col":1,"rowspan":1,"colspan":1,"text":"Dòng một Dòng hai"},
                {"row":2,"col":1,"rowspan":1,"colspan":1,"text":"Đã xong"}]}
            text=result["text"]
            self.assertEqual(text_metrics("Trước bảng Tiêu đề Kiểm tra Dòng một Dòng hai Đã xong Sau bảng",text)["token_recall"],1.0)
            self.assertEqual(text.count("Kiểm tra"),1)
            scores=table_metrics([expected],result["tables"])
            for k in ("table_shape_accuracy","table_span_accuracy","exact_cell_text_accuracy"):
                self.assertEqual(scores[k],1.0)

    def test_swapped_cell_content(self):
        a={"rows":1,"cols":2,"cells":[{"row":0,"col":i,"rowspan":1,"colspan":1,"text":t} for i,t in enumerate(["Mã","Tên"])]}
        b={"rows":1,"cols":2,"cells":[{**c,"text":t} for c,t in zip(a["cells"],["Tên","Mã"])]}
        s=table_metrics([a],[b])
        self.assertEqual(s["table_shape_accuracy"],1)
        self.assertEqual(s["exact_cell_text_accuracy"],0)

    def test_no_survivorship_in_adjusted_recall(self):
        s=summarize([{"status":"ok","word_token_recall":1.0},{"status":"error"},{"status":"missing"}])
        self.assertEqual(s["successful"],1)
        self.assertAlmostEqual(s["success_adjusted_word_recall"],1/3)

    def test_corpus_disjoint_and_integrity(self):
        corpus=ROOT/"benchmark_corpus"
        m=load_json(corpus/"manifest.json")
        self.assertEqual(len(m["cases"]),36)
        dev=select(m,"dev"); holdout=select(m,"holdout")
        self.assertEqual((len(dev),len(holdout)),(24,12))
        self.assertFalse({c["template"] for c in dev}&{c["template"] for c in holdout})
        self.assertEqual(len({c["id"] for c in m["cases"]}),36)
        for case in m["cases"]:
            validate_case(corpus,case)
            truth=load_json(corpus/case["truth"])
            self.assertTrue(truth["text"] and truth["words"])
            self.assertTrue(all(0<=w["bbox"][0]<w["bbox"][2]<=1240 and 0<=w["bbox"][1]<w["bbox"][3]<=1754 for w in truth["words"]))

    def test_missing_file_scores_missing(self):
        corpus=ROOT/"benchmark_corpus"
        case=load_json(corpus/"manifest.json")["cases"][0]
        with tempfile.TemporaryDirectory() as tmp:
            row=score_case(case,corpus,Path(tmp),Path(tmp))
        self.assertEqual(row["status"],"missing")

    def test_compare_rejects_different_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp)
            base={"manifest_sha256":"x","samples":[{"id":"A"}]}
            cand={"manifest_sha256":"x","samples":[{"id":"B"}]}
            write_json(tmp/"a.json",base);write_json(tmp/"b.json",cand)
            with self.assertRaises(ValueError): compare_reports(tmp/"a.json",tmp/"b.json",tmp/"out.json")


if __name__=="__main__":
    unittest.main()
