"""Independent authored synthetic pages; never use V20 generator or predictions."""
from pathlib import Path
import json, hashlib, random, argparse
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

W,H=1240,1754
FONTS=Path('/usr/share/fonts/truetype/dejavu')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save_json(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
class Page:
    def __init__(self, style):
        self.im=Image.new('RGB',(W,H),'white'); self.d=ImageDraw.Draw(self.im)
        self.blocks=[]; self.words=[]; self.tables=[]; self.visuals=[]; self.formulas=[]
        self.style=style
    def font(self,size,bold=False):
        return ImageFont.truetype(str(FONTS/(self.style+('-Bold' if bold else '')+'.ttf')),size)
    def wrap(self,t,f,width):
        lines=[]
        for paragraph in t.split('\n'):
            line=''
            for word in paragraph.split():
                s=(line+' '+word).strip()
                if line and self.d.textlength(s,font=f)>width: lines.append(line); line=word
                else: line=s
            if line: lines.append(line)
        return lines
    def draw_lines(self,t,x,y,width,size=28,bold=False,center=False):
        f=self.font(size,bold); boxes=[]; lines=self.wrap(t,f,width)
        for line in lines:
            px=int(x+(width-self.d.textlength(line,font=f))/2) if center else x
            bb=list(self.d.textbbox((px,y),line,font=f))
            assert 0<=bb[0]<bb[2]<=W and 0<=bb[1]<bb[3]<=H,(line,bb)
            self.d.text((px,y),line,font=f,fill='#202020')
            offset=0
            for word in line.split():
                start=line.index(word,offset); wx=px+int(self.d.textlength(line[:start],font=f))
                self.words.append({'text':word,'bbox':list(self.d.textbbox((wx,y),word,font=f))})
                offset=start+len(word)
            boxes.append(bb); y+=size+12
        return y,[min(b[0] for b in boxes),min(b[1] for b in boxes),max(b[2] for b in boxes),max(b[3] for b in boxes)] if boxes else [x,y,x,y]
    def text(self,t,y,x=90,width=1060,size=28,bold=False,center=False):
        y,bb=self.draw_lines(t,x,y,width,size,bold,center)
        self.blocks.append({'kind':'text','text':t,'bbox':bb})
        return y+20
    def title(self,t,y=95): return self.text(t,y,size=35,bold=True,center=True)
    def table(self,y,widths,cells,x=90,size=25):
        cols=len(widths); rows=max(r+rs for r,c,rs,cs,t in cells); xs=[x]
        for w in widths: xs.append(xs[-1]+w)
        heights=[72]*rows; seen=set()
        for r,c,rs,cs,t in cells:
            for rr in range(r,r+rs):
                for cc in range(c,c+cs):
                    assert (rr,cc) not in seen; seen.add((rr,cc))
            needed=len(self.wrap(t,self.font(size,r==0),xs[c+cs]-xs[c]-24))*(size+12)+20
            if sum(heights[r:r+rs])<needed: heights[r+rs-1]+=needed-sum(heights[r:r+rs])
        assert len(seen)==rows*cols
        ys=[y]
        for h in heights: ys.append(ys[-1]+h)
        assert ys[-1]<H
        data=[]
        for r,c,rs,cs,t in sorted(cells):
            bb=[xs[c],ys[r],xs[c+cs],ys[r+rs]]
            self.d.rectangle(bb,outline='#444444',width=2,fill='#e9eef2' if r==0 else 'white')
            if t:
                end,tbb=self.draw_lines(t,bb[0]+12,bb[1]+7,bb[2]-bb[0]-24,size,r==0)
                assert tbb[2]<=bb[2] and tbb[3]<=bb[3]
            data.append(dict(row=r,col=c,rowspan=rs,colspan=cs,text=t,coordinate=bb))
        self.tables.append(dict(rows=rows,cols=cols,cells=data))
        self.blocks.append(dict(kind='table',text=' '.join(c['text'] for c in data),bbox=[xs[0],y,xs[-1],ys[-1]]))
        return ys[-1]+32
    def grid(self,y,widths,rows,**kw):
        return self.table(y,widths,[(r,c,1,1,t) for r,row in enumerate(rows) for c,t in enumerate(row)],**kw)
    def figure(self,y,x=160,w=920,h=260,style=0):
        d=self.d; d.rectangle((x,y,x+w,y+h),fill='#f1f5f4',outline='#596668',width=2)
        if style%2==0:
            pts=[(x+30+i*(w-60)//6,y+h-25-v) for i,v in enumerate([38,97,64,155,113,190,170])]
            d.line(pts,fill='#245d75',width=7)
            for a,b in pts:d.ellipse((a-6,b-6,a+6,b+6),fill='#cf773d')
        else:
            for i in range(4):
                a=x+40+i*(w-80)//4; b=y+55+(i%2)*85
                d.rounded_rectangle((a,b,a+(w-80)//5,b+75),12,fill=['#5a8792','#95aa77','#c28d65','#827da5'][i])
                if i<3:d.line((a+(w-80)//5,b+38,a+(w-80)//4,b+38),fill='#444444',width=5)
        self.visuals.append([x,y,x+w,y+h]); return y+h+30
    def formula(self,s,latex,y):
        f=self.font(38); x=int((W-self.d.textlength(s,font=f))/2)
        bb=list(self.d.textbbox((x,y),s,font=f)); self.d.text((x,y),s,font=f,fill='black')
        self.formulas.append(dict(display=s,latex=latex,bbox=bb)); return y+100
    def truth(self):
        return dict(text='\n'.join(b['text'] for b in self.blocks),blocks=self.blocks,words=self.words,tables=self.tables,visual_count=len(self.visuals),visuals=self.visuals,formulas=self.formulas,expected_pages=1,reference_size=[W,H])
TOPICS=[
('Lịch giao nhận thiết bị','bộ phận hậu cần','kiểm tra mã niêm phong','xe vận chuyển'),
('Kiểm kê phòng thực hành','tổ kỹ thuật','đối chiếu phiếu bàn giao','bàn thao tác'),
('Thông báo điều phối nhân sự','nhóm vận hành','xác nhận lịch trực','ca sáng'),
('Biên bản nghiệm thu kho','ban quản lý','đo độ ẩm tại vị trí lưu trữ','kệ phía nam'),
('Phiếu đề nghị mua vật tư','tổ bảo trì','kiểm tra kích thước phụ tùng','máy đóng gói'),
('Theo dõi mẫu nước','phòng phân tích','ghi kết quả định lượng','mẫu đối chứng'),
('Đối chiếu hàng nhập','đội kiểm đếm','so sánh số lô','kiện hàng'),
('Bảng phân bổ chi phí','bộ phận tài chính','kiểm tra chứng từ','khoản dự toán'),
('Thông số cảm biến','nhóm đo lường','hiệu chuẩn thiết bị','đầu dò'),
('Lịch kiểm tra định kỳ','tổ an toàn','ghi nhận các điểm kiểm soát','khu vực cửa'),
('Bản tin thư viện','nhóm phục vụ','phân loại tài liệu','quầy mượn sách'),
('Hướng dẫn chăm sóc cây','tổ cảnh quan','theo dõi độ ẩm đất','luống cây'),
('Sổ tay tiết kiệm năng lượng','nhóm truyền thông','đo mức tiêu thụ','đèn hành lang'),
('Thông tin triển lãm','ban tổ chức','đánh dấu vị trí trưng bày','gian giới thiệu'),
('Sơ đồ luồng xử lý','nhóm thiết kế','xác định các bước chuyển tiếp','phiếu yêu cầu'),
('Theo dõi mức nước','tổ quan trắc','ghi mực nước mỗi buổi','trạm đo'),
('Quy trình đóng gói','đội sản xuất','kiểm tra mép hàn','bao bì'),
('Báo cáo khảo sát tuyến','nhóm khảo sát','ghi lại tín hiệu bất thường','điểm quan sát'),
('Bài tập chuyển động','lớp thực hành','tính vận tốc trung bình','vật chuyển động'),
('Bài tập đại số','lớp ôn tập','biến đổi biểu thức','phương trình'),
('Bài tập điện học','nhóm thí nghiệm','đọc giá trị điện trở','mạch điện'),
('Bài tập xác suất','lớp thống kê','tính khả năng xuất hiện','biến cố'),
('Hồ sơ bàn giao máy','nhóm tiếp nhận','kiểm tra phụ kiện','thiết bị'),
('Hồ sơ bàn giao máy','nhóm tiếp nhận','ghi tình trạng sau thử nghiệm','bộ điều khiển'),
('Báo cáo giám sát vườn','tổ khảo sát','phân tích điều kiện ánh sáng','khu trồng'),
('Báo cáo giám sát vườn','tổ khảo sát','lập kế hoạch tưới','khu ươm'),
('Phiếu theo dõi giao ca','đội trực','ghi nhận số giờ hoạt động','máy bơm'),
('Nhật ký bảo dưỡng','tổ cơ điện','đo nhiệt độ động cơ','trục truyền'),
('Danh sách kiểm tra đơn','nhóm điều phối','đối chiếu số lượng kiện','tuyến giao'),
('Ghi nhận kiểm định','đội kiểm tra','đọc thông số trên đồng hồ','bộ đo')]
def make(i):
    title,team,act,obj=TOPICS[i]; p=Page('DejaVuSans' if i%3==0 else 'DejaVuSerif')
    family=('administrative' if i<5 else 'complex_table' if i<10 else 'columns' if i<14 else 'visual' if i<18 else 'formula' if i<22 else 'multipage' if i<26 else 'degraded')
    code=f'HS-{741+i:04d}/{26+i%3}'
    intro=f'{team.capitalize()} lập hồ sơ {code} để {act}. Phạm vi thực hiện bao gồm {obj} và các hạng mục liên quan.'
    detail=f'Khi phát hiện chênh lệch, người phụ trách phải lưu kết quả đo gốc, đánh dấu vị trí cần xác minh và bàn giao bản ghi cho {team}. Không chỉnh sửa số trên phiếu đã ký.'
    ending=f'Đợt kiểm tra tiếp theo dự kiến ngày {3+i%23:02d}/11/2026. Hồ sơ được lưu tại ngăn {i+2:02d}, mã xác nhận XN-{811+i}.'
    if i<5:
        p.text('ĐƠN VỊ DỊCH VỤ MINH HẢI',65,x=90,width=510,size=22,bold=True,center=True)
        p.text('PHIẾU NỘI BỘ – BẢN THỬ',65,x=650,width=500,size=22,bold=True,center=True)
        y=p.title(title.upper(),184); y=p.text('Số: '+code,y,size=25)
        y=p.text(intro,y); y=p.grid(y,[170,500,390],[['Mục','Nội dung','Hạn thực hiện'],['01',act,'12/11/2026'],['02',obj,f'{16+i}/11/2026']])
        y=p.text(detail,y)
        if i in (1,3):
            y=p.text('Các mục đối chiếu trước khi xác nhận:',y,bold=True)
            for k,t in enumerate(['Sổ bàn giao, thời gian tiếp nhận và người trực tiếp thực hiện.', 'Các vị trí có dấu hiệu bất thường hoặc chưa đủ bằng chứng.', 'Bản sao chứng từ, mẫu thử và danh sách hạng mục còn thiếu.'],1):
                y=p.text(f'{k}. {t}',y,x=150,width=990,size=25)
        if i==4:
            y=p.grid(y,[400,330,330],[['Hạng mục','Dự kiến','Xác nhận'],['Phụ tùng thay thế','18 bộ',''],['Dụng cụ kiểm tra','02 bộ','Chờ']])
        y=p.text(ending,y); p.text('Người lập phiếu',y+40,x=650,width=500,center=True,bold=True)
    elif i<10:
        y=p.title(title.upper()); y=p.text(intro,y)
        values=[f'{128+i},75',f'{62+i} – {84+i}',f'± 0,{i+2}',f'{20+i} °C',f'{i+2}/16']
        cells=[(0,0,2,1,'Nhóm'),(0,1,1,2,'Kết quả ghi nhận'),(0,3,2,1,'Ghi chú'),(1,1,1,1,'Mã'),(1,2,1,1,'Giá trị')]
        for r in range(2,7):
            if r==2: cells.append((r,0,3,1,'Đợt A'))
            if r==5: cells.append((r,0,2,1,'Đợt B'))
            cells.extend([(r,1,1,1,f'MH-{i*10+r:03d}'),(r,2,1,1,values[r-2]),(r,3,1,1,['Đạt','','Cần xác minh','Đã ghi','Không đổi'][r-2])])
        y=p.table(y,[170,240,255,395],cells,size=24); y=p.text(detail,y)
        if i==6:
            y=p.text('Khi mở kiện, ghi số lượng thực tế theo từng lớp. Những kiện có dấu hiệu hư hỏng phải được cách ly để lập biên bản riêng. Các phiếu được lưu cùng danh sách mã hàng.',y)
        if i%2: y=p.grid(y,[420,320,320],[['Đối chứng','Mốc','Sai lệch'],['Lần cuối','08:35','0,07%']])
        p.text(ending,y)
    elif i<14:
        y=p.title(title.upper()); y=p.text(intro,y)
        a=p.text('A. Nội dung chính',y,x=90,width=475,bold=True,size=26)
        a=p.text(f'{act.capitalize()} được thực hiện theo từng khu vực. Đối với {obj}, cần xác nhận vị trí trước khi bắt đầu và ghi lại thời điểm kết thúc.',a,x=90,width=475,size=25)
        a=p.text(detail,a,x=90,width=475,size=25)
        b=p.text('B. Lưu ý bổ sung',y+int(i%2)*35,x=650,width=500,bold=True,size=26)
        b=p.text(f'Tài liệu {code} chỉ dùng trong đợt thử nghiệm. Mỗi nhóm được giao {i+7} mục, thời lượng tối đa 45 phút.',b,x=650,width=500,size=25)
        b=p.text('Các bản ghi được đánh số liên tục. Trước khi bàn giao, kiểm tra các mục bỏ trống và đối chiếu với nhật ký tại chỗ.',b,x=650,width=500,size=25)
        if i in (11,13):
            a=p.text('Ghi chú thực hành: thực hiện theo hướng dẫn, nếu chưa rõ quy trình thì hỏi người phụ trách trước khi tiến hành.',a,x=90,width=475,size=25)
        y=p.text(ending,max(a,b)+40,bold=True)
        if i==13: p.grid(y,[340,340,380],[['Khu A','Khu B','Khu C'],['18 gian','27 gian','9 gian']])
    elif i<18:
        y=p.title(title.upper()); y=p.text(intro,y); y=p.figure(y,style=i,h=280)
        y=p.text('Hình A. Minh họa bố trí và biến thiên theo từng điểm.',y,size=24,center=True)
        y=p.text(detail,y)
        if i==15: y=p.grid(y,[350,350,360],[['Buổi','Mức','Ghi chú'],['Sáng','27,8 cm','Ổn định'],['Chiều','31,2 cm','Tăng']])
        y=p.figure(y,x=260,w=710,h=220,style=i+1)
        y=p.text('Hình B. Kết quả tổng hợp của nhóm.',y,size=24,center=True); p.text(ending,y)
    elif i<22:
        y=p.title(title.upper()); y=p.text('Đề luyện tập – không sử dụng kết quả làm dữ liệu đo thực tế.',y,size=24)
        equations=[ [('v = s / t',r'v=\frac{s}{t}'),('a = (v₂ − v₁) / t',r'a=\frac{v_2-v_1}{t}')], [('x² + 7x − 18 = 0','x^2+7x-18=0'),('Δ = b² − 4ac',r'\Delta=b^2-4ac')], [('U = I × R',r'U=I\times R'),('P = I²R','P=I^2R')], [('P(A) = m / n',r'P(A)=\frac{m}{n}'),('P(A ∩ B) ≤ P(A)',r'P(A\cap B)\le P(A)')]][i-18]
        for j,(s,l) in enumerate(equations):
            y=p.text(f'Câu {j+1}. Hãy {act} theo biểu thức sau, giải thích ý nghĩa của từng đại lượng.',y)
            y=p.formula(s,l,y); y=p.text(f'Cho dữ kiện {14+i+j}, giá trị giới hạn {i+6} và sai số ± 0,25. Trình bày các bước tính.',y)
        y=p.text('Câu 3. Ghi lại điều kiện áp dụng của công thức; nếu thiếu dữ kiện hãy nêu rõ đại lượng chưa biết. Không làm tròn kết quả ở bước trung gian.',y)
        p.text('Hết – kiểm tra lại dấu và đơn vị trước khi nộp bài.',y,center=True,bold=True)
    elif i<26:
        n=(i-22)%2+1; y=p.title(title.upper()+f' – TRANG {n}')
        y=p.text('Mã hồ sơ liên trang: '+('BD-441' if i<24 else 'GS-592'),y)
        y=p.text(intro,y)
        y=p.grid(y,[200,550,310],[['STT','Hạng mục','Kết quả'],[str(n*3-2),obj,'Đã ghi nhận'],[str(n*3-1),act,f'{i+7},25'],[str(n*3),team,'Chờ xác nhận']])
        y=p.text(detail,y); y=p.text(ending,y)
        p.text(f'Trang {n}/2',1520,size=22,center=True)
    else:
        y=p.title(title.upper()); y=p.text(intro,y)
        y=p.grid(y,[220,280,290,270],[['Mã điểm','Giờ','Chỉ số','Đơn vị'],[f'KT-{i+1}','07:45',f'{i+18},08','°C'],[f'KT-{i+2}','11:20','± 0,15','%'],[f'KT-{i+3}','15:05','46 – 59','kPa']])
        y=p.text(detail,y); p.text(ending,y)
    return p,family

def distortion(im,i):
    if i not in (3,8,12,16,20,24,26,27,28,29): return im,'clean'
    arr=np.array(im).astype(float); yy,xx=np.mgrid[:H,:W]
    rng=np.random.default_rng(20400+i)
    mode=i%4
    shade=.68+.29*xx/W if mode==0 else .80+.17*np.cos((xx/W-.5)*np.pi)
    if mode==1: shade=shade-.24*np.exp(-((xx-W*.6)/110)**2)
    arr=np.clip(arr*shade[:,:,None]+rng.normal(0,2,(H,W,1)),0,255).astype('uint8')
    im=Image.fromarray(arr)
    if mode==2:
        im=im.rotate(3.5,Image.Resampling.BICUBIC,expand=True,fillcolor='#8c8174')
    elif mode==3:
        # Perspective coefficients: output quadrilateral -> original page.
        src=[(65,90),(W+5,32),(W+55,H+60),(20,H+100)]
        dst=[(0,0),(W-1,0),(W-1,H-1),(0,H-1)]
        mat=[]; rhs=[]
        for (x,y),(u,v) in zip(src,dst):
            mat.extend([[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]);rhs.extend([u,v])
        coeff=np.linalg.solve(mat,rhs)
        im=im.transform((W+100,H+135),Image.Transform.PERSPECTIVE,coeff,Image.Resampling.BICUBIC,fillcolor='#988977')
    else: im=im.resize((930,1316),Image.Resampling.LANCZOS).filter(ImageFilter.GaussianBlur(.65))
    return im,'dim' if mode<=1 else 'photo'
def generate(root):
    root.mkdir(parents=True,exist_ok=False); (root/'images').mkdir(); (root/'ground_truth').mkdir()
    cases=[]
    for i in range(30):
        p,family=make(i); im,variant=distortion(p.im,i); sid=f'v24_{i+1:02d}'
        f=root/'images'/(sid+('.png' if variant=='clean' else '.jpg')); im.save(f,**({'quality':85} if variant!='clean' else {}))
        t=root/'ground_truth'/(sid+'.json'); save_json(t,p.truth())
        case=dict(id=sid,template=TOPICS[i][0],family=family,split='holdout',variant=variant,image=f.relative_to(root).as_posix(),truth=t.relative_to(root).as_posix(),sha256=sha(f),truth_sha256=sha(t))
        if 22<=i<26: case.update(document_id='BD-441' if i<24 else 'GS-592',page_index=(i-22)%2+1)
        cases.append(case)
    save_json(root/'manifest.json',dict(schema_version=1,description='V24 independent authored synthetic pages; not real photographs',dataset_kind='synthetic',cases=cases))
if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('destination',type=Path); a.add_argument('--font-dir',type=Path,default=FONTS); args=a.parse_args(); FONTS=args.font_dir; generate(args.destination)
