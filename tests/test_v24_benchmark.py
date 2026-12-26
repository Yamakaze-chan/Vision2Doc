import sys, unittest, tempfile, shutil, json
from pathlib import Path
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import v24_benchmark as v
from benchmark import score as old

def truth(text='Mã AB-218. Nhiệt độ 28 °C.'):
    return dict(text=text,blocks=[dict(kind='text',text=text)],tables=[],words=[],visual_count=0,formulas=[],expected_pages=1,reference_size=[1240,1754])
class Tests(unittest.TestCase):
    def test_clean(self):
        t=truth()
        d=dict(text=t['text'],tables=[],drawings=0,equations=[],textbox_count=0)
        self.assertEqual(v.issues_for(t,d),[])
    def test_numeric_symbol(self):
        t=truth()
        d=dict(text='Mã AB.218. Nhiệt độ 20 ?C.',tables=[],drawings=0,equations=[],textbox_count=0)
        issues=v.issues_for(t,d)
        self.assertIn('critical_token_difference',[x['code'] for x in issues])
        item=next(x for x in issues if x['code']=='critical_token_difference')
        self.assertIn('28',item['expected']);self.assertIn('20',item['observed'])
    def test_exact_hyphen(self):
        self.assertNotEqual(v.diff_critical('10 – 45','10 - 45'),([],[]))
    def test_reordered(self):
        a='Mùa mưa cần kiểm tra tất cả thiết bị trước lúc vận hành.'
        b='Các tài liệu ghi chi tiết từng bước xử lý trong ngày.'
        t=truth(a+'\n'+b);t['blocks']=[dict(kind='text',text=x) for x in [a,b]]
        d=dict(text=b+'\n'+a,tables=[],drawings=0,equations=[],textbox_count=0)
        self.assertIn('possible_reading_order',[x['code'] for x in v.issues_for(t,d)])
    def test_missing_block(self):
        t=truth('Mục đặc biệt không được loại bỏ khỏi hồ sơ tổng hợp.')
        d=dict(text='',tables=[],drawings=0,equations=[],textbox_count=0)
        self.assertIn('possible_block_loss_or_fragmentation',[x['code'] for x in v.issues_for(t,d)])
    def test_cell_swap(self):
        cells=[dict(row=0,col=i,rowspan=1,colspan=1,text=t) for i,t in enumerate(['28','20'])]
        table=dict(rows=1,cols=2,cells=cells); t=truth('28 20')
        t['tables']=[table]
        swapped=[dict(c,text=cells[1-i]['text']) for i,c in enumerate(cells)]
        d=dict(text='20 28',tables=[dict(table,cells=swapped)],drawings=0,equations=[],textbox_count=0)
        self.assertEqual(sum(x['code']=='cell_text_difference' and x['priority']=='P1' for x in v.issues_for(t,d)),2)
    def test_unicode_minus(self):
        self.assertEqual(v.exact_tokens('x − 2'),['x','−','2'])
    def test_native_equation_and_visual(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.docx'; d=Document(); par=d.add_paragraph('Dữ kiện')
            math=OxmlElement('m:oMath'); r=OxmlElement('m:r'); mt=OxmlElement('m:t'); mt.text='x=2';r.append(mt);math.append(r);par._p.append(math); d.save(p)
            observed=v.read_doc(p)
            self.assertEqual(len(observed['equations']),1)
            t=truth('Dữ kiện');t['formulas']=[{'display':'x=2'}];t['visual_count']=1
            codes=[x['code'] for x in v.issues_for(t,observed)]
            self.assertIn('equation_semantic_review',codes); self.assertIn('visual_count_shortfall',codes)
            self.assertNotIn('equation_count_difference',codes)
    def test_invalid_truth(self):
        t=truth();t['expected_pages']=2
        with self.assertRaises(ValueError):v.validate_truth(t)
    def test_corpus(self):
        m=v.validate(ROOT/'benchmark_v24_synthetic')
        self.assertEqual(len(m['cases']),30)
        self.assertEqual(len({c['truth_sha256'] for c in m['cases']}),30)
    def test_intake_freeze(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);(base/'photos').mkdir(); Image.new('RGB',(200,300),'white').save(base/'photos'/'a.png')
            root=base/'corpus';v.intake(base/'photos',root)
            with self.assertRaises(ValueError):v.freeze(root)
            p=root/'ground_truth'/'real_001.json';t=truth();t['annotation_complete']=True;old.write_json(p,t)
            v.freeze(root);self.assertEqual(v.validate(root)['dataset_kind'],'real')
            p.write_text('{}')
            with self.assertRaises(ValueError):v.validate(root)
if __name__=='__main__':unittest.main()
