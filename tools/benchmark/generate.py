"""Generate ORIGINAL synthetic Vietnamese document benchmarks, not real documents."""
from __future__ import annotations
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 1240, 1754
TITLE, BODY, SMALL = 32, 27, 23
LEFT, RIGHT = 115, 1125
PARAS = [
    "Để bảo đảm tiến độ thực hiện công việc, các bộ phận cần thống nhất kế hoạch, phân công nhiệm vụ cụ thể và cập nhật kết quả theo từng giai đoạn. Những vấn đề phát sinh phải được ghi nhận đầy đủ để có phương án xử lý phù hợp.",
    "Đơn vị chịu trách nhiệm tổng hợp thông tin, kiểm tra hồ sơ và đối chiếu với số liệu đã ghi nhận. Sau khi hoàn tất, kết quả được chuyển đến các bộ phận liên quan để phối hợp thực hiện và lưu trữ theo quy trình.",
    "Trong quá trình triển khai, đề nghị người phụ trách thường xuyên kiểm tra chất lượng, báo cáo khó khăn và đề xuất biện pháp điều chỉnh. Các nội dung chưa thống nhất sẽ được thảo luận tại cuộc họp tiếp theo.",
    "Các tài liệu kèm theo phải được sắp xếp theo đúng thứ tự, có thông tin rõ ràng và dễ tra cứu. Trường hợp phát hiện sai sót, cần thông báo kịp thời và bổ sung nội dung trước khi xác nhận hoàn thành.",
    "Kế hoạch được xây dựng trên cơ sở nhu cầu thực tế và khả năng đáp ứng của từng nhóm. Mọi thay đổi về thời gian, địa điểm hoặc nguồn lực đều cần được thông báo trước để tránh ảnh hưởng đến tiến độ chung.",
    "Bộ phận tổng hợp sẽ rà soát các nhiệm vụ đã hoàn thành, ghi nhận các đề xuất cải tiến và cập nhật danh sách công việc còn lại. Kết quả cuối cùng là cơ sở để đánh giá hiệu quả triển khai."
]


@lru_cache(maxsize=32)
def font(size, bold=False, italic=False):
    # Fonts installed on Windows or Linux; --font-dir permits explicit override.
    names = (["timesbi.ttf", "DejaVuSerif-BoldItalic.ttf", "NotoSerif-BoldItalic.ttf"] if bold and italic else
             ["timesbd.ttf", "DejaVuSerif-Bold.ttf", "NotoSerif-Bold.ttf"] if bold else
             ["timesi.ttf", "DejaVuSerif-Italic.ttf", "NotoSerif-Italic.ttf"] if italic else
             ["times.ttf", "DejaVuSerif.ttf", "NotoSerif-Regular.ttf"])
    paths = [Path(os.environ["BENCHMARK_FONT_DIR"])] if "BENCHMARK_FONT_DIR" in os.environ else []
    paths += [Path(os.environ.get("WINDIR","C:/Windows"))/"Fonts",
              Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/noto")]
    for path in paths:
        for name in names:
            try:
                return ImageFont.truetype(str(path/name), size)
            except OSError:
                pass
    raise RuntimeError("Không tìm thấy font hỗ trợ tiếng Việt. Dùng --font-dir.")


class Page:
    def __init__(self, title, seed):
        self.image = Image.new("RGB",(W,H),"white")
        self.draw = ImageDraw.Draw(self.image)
        self.boxes, self.blocks, self.tables, self.visuals, self.words = [], [], [], [], []
        self.region = 0
        self.rng = random.Random(seed)
        self.title = title

    def wrap(self, text, width, f):
        out=[]
        for paragraph in text.split("\n"):
            line=""
            for word in paragraph.split():
                trial = (line+" "+word).strip()
                if line and self.draw.textlength(trial,font=f)>width:
                    out.append(line); line=word
                else: line=trial
            if line: out.append(line)
        return out

    def record_words(self,line,x,y,f):
        offset=0
        for word in line.split():
            start=line.find(word,offset)
            if start<0: continue
            px=x+self.draw.textlength(line[:start],font=f)
            bb=list(map(int,self.draw.textbbox((int(px),y),word,font=f)))
            self.words.append({"text":word,"bbox":bb})
            offset=start+len(word)

    def text(self,text,x,y,width=RIGHT-LEFT,size=BODY,bold=False,italic=False,
             align="left",label="text", line_gap=10):
        f=font(size,bold,italic)
        lines=self.wrap(text,width,f)
        self.region+=1
        coords=[]
        for idx,line in enumerate(lines):
            length=self.draw.textlength(line,font=f)
            px=x if align=="left" else x+(width-length)/2 if align=="center" else x+width-length
            self.draw.text((int(px),y),line,font=f,fill=(25,25,25))
            self.record_words(line,int(px),y,f)
            bbox=list(map(int,self.draw.textbbox((int(px),y),line,font=f)))
            if bbox[0]<0 or bbox[2]>W or bbox[1]<0 or bbox[3]>H:
                raise ValueError(f"Text overflow: {self.title} {bbox} {line}")
            self.boxes.append({"label":label,"normalized_label":label,"coordinate":bbox,
              "text":line,"region_id":self.region,"score":1.0,"sub_label":f"{label}_line_{idx+1}",
              "segments":[{"type":"text","text":line,"coordinate":bbox}]})
            coords.append(bbox)
            y+=size+line_gap
        if coords:
            self.blocks.append({"kind":"text","text":" ".join(lines),
                "bbox":[min(b[0] for b in coords),min(b[1] for b in coords),max(b[2] for b in coords),max(b[3] for b in coords)]})
        return y

    def paragraphs(self,y,count,x=LEFT,width=RIGHT-LEFT,start=0,size=BODY):
        for i in range(count):
            y=self.text(PARAS[(start+i)%len(PARAS)],x,y,width,size=size)+19
        return y

    def header(self, left, right):
        a=self.text(left,LEFT,84,470,size=25,bold=True,align="center",label="doc_title",line_gap=7)
        b=self.text(right,650,84,475,size=25,bold=True,align="center",label="doc_title",line_gap=7)
        return max(a,b)+45

    def heading(self,text,y):
        return self.text(text,LEFT,y,size=TITLE,bold=True,align="center",label="doc_title")+34

    def table(self,y, widths, cells, row_heights=None, x=LEFT, size=SMALL):
        """cells: (row,col,rowspan,colspan,text); no overlapping logical slots."""
        cols=len(widths)
        rows=max(r+rs for r,c,rs,cs,text in cells)
        xs=[x]
        for w in widths: xs.append(xs[-1]+w)
        f=font(size)
        if row_heights is None:
            row_heights=[60]*rows
            for r,c,rs,cs,text in cells:
                lines=self.wrap(text,xs[c+cs]-xs[c]-22,font(size,r==0))
                required=len(lines)*(size+7)+22
                if rs==1: row_heights[r]=max(row_heights[r],required)
                elif sum(row_heights[r:r+rs])<required: row_heights[r+rs-1]+=required-sum(row_heights[r:r+rs])
        ys=[y]
        for h in row_heights: ys.append(ys[-1]+h)
        values=[]
        slots=set()
        for r,c,rs,cs,text in sorted(cells):
            for rr in range(r,r+rs):
                for cc in range(c,c+cs):
                    if (rr,cc) in slots: raise ValueError("Overlapping cells")
                    slots.add((rr,cc))
            bb=[xs[c],ys[r],xs[c+cs],ys[r+rs]]
            self.draw.rectangle(bb,outline=(60,60,60),width=2)
            ff=font(size,r==0)
            lines=self.wrap(text,bb[2]-bb[0]-22,ff)
            lines_out=[]
            for k,line in enumerate(lines):
                py=bb[1]+9+k*(size+7)
                self.draw.text((bb[0]+11,py),line,font=ff,fill=(25,25,25))
                self.record_words(line,bb[0]+11,py,ff)
                lb=list(map(int,self.draw.textbbox((bb[0]+11,py),line,font=ff)))
                assert lb[2]<=bb[2] and lb[3]<=bb[3], (text,bb,lb)
                lines_out.append({"coordinate":lb,"text":line,"segments":[{"type":"text","coordinate":lb,"text":line}]})
            values.append({"row":r,"col":c,"rowspan":rs,"colspan":cs,
                           "coordinate":bb,"text":"\n".join(lines),"lines":lines_out})
        assert len(slots)==rows*cols and ys[-1]<H, (rows,cols,len(slots),ys[-1])
        table={"rows":rows,"cols":cols,"mode":"bordered","span_reliable":True,"cells":values}
        self.boxes.append({"coordinate":[xs[0],ys[0],xs[-1],ys[-1]],"label":"table","normalized_label":"table","table":table,"score":1.0})
        self.blocks.append({"kind":"table","text":" ".join(c["text"] for c in values),"bbox":[xs[0],ys[0],xs[-1],ys[-1]]})
        self.tables.append(table)
        return ys[-1]+30

    def regular_table(self,y,widths,data,x=LEFT,size=SMALL):
        return self.table(y,widths,[(r,c,1,1,t) for r,row in enumerate(data) for c,t in enumerate(row)],x=x,size=size)

    def figure(self,x,y,w,h,signature=False):
        bb=[x,y,x+w,y+h]
        if signature:
            self.draw.line([(x+10,y+h-15),(x+w-5,y+h-15)],fill=(80,80,80),width=2)
            pts=[(x+10,y+h-24),(x+58,y+15),(x+82,y+h-35),(x+120,y+25),(x+150,y+h-40),(x+w-10,y+h-60)]
            self.draw.line(pts,fill=(42,69,125),width=5,joint="curve")
        else:
            self.draw.rectangle(bb,outline=(90,90,90),width=2,fill=(243,246,248))
            self.draw.line((x+35,y+h-35,x+w-25,y+h-35),fill="black",width=3)
            for i,ratio in enumerate((.38,.56,.47,.78,.65)):
                bx=x+45+i*(w-90)//5
                self.draw.rectangle((bx,y+h-35-int((h-70)*ratio),bx+(w-100)//7,y+h-36),fill=(80+i*12,110+i*8,140+i*5))
        self.boxes.append({"coordinate":bb,"label":"image","normalized_label":"image","score":1.0})
        self.visuals.append(bb)
        return y+h+24

    def footer(self,y):
        self.text("Tài liệu giả lập phục vụ kiểm thử", LEFT,y,size=SMALL,italic=True,align="center")


def make_page(index,name):
    p=Page(name,100+index)
    if name=="official_letter":
        y=p.header("TRUNG TÂM NGHIÊN CỨU HỒNG VÂN\nPHÒNG TỔNG HỢP",
                   "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM\nĐộc lập – Tự do – Hạnh phúc")
        y=p.text("Số: 125/TH-HV",LEFT,y,470,size=SMALL)
        p.text("Ngày 18 tháng 9 năm 2026",650,y-33,475,italic=True,align="center",size=SMALL)
        y=p.heading("Về việc phối hợp kiểm tra hồ sơ",y+34)
        y=p.text("Kính gửi: Các đơn vị phụ trách",LEFT,y,align="center",bold=True)+24
        y=p.paragraphs(y,6)
        p.text("Nơi nhận:\nCác đơn vị liên quan;\nLưu: Bộ phận tổng hợp.",LEFT,y,470,size=SMALL)
        y=p.text("PHỤ TRÁCH ĐƠN VỊ",650,y,475,bold=True,align="center")
        y=p.figure(800,y,200,85,True)
    elif name=="notice":
        y=p.heading("THÔNG BÁO LỊCH KIỂM TRA",110)
        y=p.text("Thời gian thực hiện: Từ ngày 12 đến ngày 18 tháng 10",LEFT,y,bold=True)+25
        y=p.paragraphs(y,2,start=3)
        for i,t in enumerate(["Chuẩn bị hồ sơ theo danh mục đã thống nhất.","Bố trí người phụ trách trực tiếp tại khu vực kiểm tra.","Gửi báo cáo sau khi kết thúc từng đợt.","Thông báo các vấn đề cần hỗ trợ trong ngày."],1):
            y=p.text(f"{i}. {t}",LEFT+35,y,RIGHT-LEFT-35)+11
        y=p.paragraphs(y+25,2,start=1)
    elif name=="report":
        y=p.heading("BÁO CÁO TIẾN ĐỘ THỰC HIỆN",100)
        for i,t in enumerate(["I. Kết quả thực hiện","II. Tình hình phối hợp","III. Các nội dung cần rà soát","IV. Kế hoạch tiếp theo"]):
            y=p.text(t,LEFT,y,bold=True,label="paragraph_title")+12
            y=p.paragraphs(y,2,start=2*i)
    elif name=="meeting":
        y=p.heading("BIÊN BẢN LÀM VIỆC",105)
        y=p.text("Thời gian: 09 giờ 30 phút, ngày 14 tháng 11 năm 2026\nĐịa điểm: Phòng họp số 3\nThành phần: Đại diện các bộ phận chuyên môn",LEFT,y)+28
        y=p.text("Nội dung thảo luận",LEFT,y,bold=True,label="paragraph_title")+18
        y=p.paragraphs(y,3,start=1)
        y=p.text("Kết luận: Các nhóm gửi hồ sơ tổng hợp trước ngày 20 tháng 11.",LEFT,y,bold=True)+48
        p.text("NGƯỜI GHI BIÊN BẢN",LEFT,y,475,align="center",bold=True,size=SMALL)
        p.text("NGƯỜI CHỦ TRÌ",650,y,475,align="center",bold=True,size=SMALL)
    elif name=="inventory":
        y=p.heading("BẢNG THEO DÕI VẬT TƯ",100)
        y=p.paragraphs(y,1)
        data=[["Mã vật tư","Tên vật tư","Số lượng","Ghi chú"]]+[[f"VT-{i:03d}",n,str(q),t] for i,(n,q,t) in enumerate([
            ("Giấy in A4",48,"Đã kiểm tra"),("Bìa hồ sơ",126,"Kho số 2"),("Mực in",15,"Còn hạn"),("Kẹp tài liệu",72,"Đợt bổ sung"),("Túi hồ sơ",90,"Chờ phân phối"),("Nhãn đánh dấu",35,"Bảo quản khô"),("Sổ theo dõi",28,"Kho số 1"),("Bút bi",84,"Đợt bổ sung"),("Giấy ghi chú",42,"Đã phân loại"),("Băng keo",21,"Chờ kiểm tra")],1)]
        y=p.regular_table(y,[180,370,180,280],data)
        y=p.paragraphs(y,2,start=3)
    elif name=="comparison":
        y=p.header("CÔNG TY MẪU AN HÒA\nBỘ PHẬN QUẢN LÝ", "THÔNG TIN CẬP NHẬT\nPHIẾU ĐỐI CHIẾU")
        y=p.paragraphs(y,1,start=1)
        data=[["Hạng mục","Nội dung ban đầu","Nội dung điều chỉnh"],
              ["Nơi lưu hồ sơ","Khu lưu trữ phía đông, phòng số 4.","Khu lưu trữ phía nam, phòng số 2."],
              ["Thời gian bàn giao","Dự kiến hoàn tất trong tháng 10 sau khi tổng hợp.","Hoàn tất vào ngày 18 tháng 11 sau khi kiểm tra."],
              ["Người theo dõi","Bộ phận hỗ trợ và quản lý hồ sơ.","Nhóm kiểm tra chất lượng phối hợp bộ phận hỗ trợ."]]
        y=p.regular_table(y,[260,375,375],data)
        y=p.paragraphs(y,5,start=2)
    elif name=="request_form":
        y=p.heading("PHIẾU ĐỀ NGHỊ HỖ TRỢ",106)
        y=p.text("Mã phiếu: HT-2026-018\nNgày lập: 05 tháng 12 năm 2026",LEFT,y)+25
        y=p.regular_table(y,[285,725],[["Thông tin","Nội dung"],["Đơn vị đề nghị","Nhóm kiểm tra tài liệu"],["Nội dung hỗ trợ","Kiểm tra dữ liệu lưu trữ và bổ sung danh mục hồ sơ"],["Thời hạn","Trước ngày 16 tháng 12 năm 2026"],["Mức độ","Bình thường"]])
        y=p.text("Lý do đề nghị",LEFT,y,bold=True,label="paragraph_title")+10
        y=p.paragraphs(y,2,start=4)
        y=p.text("Ý kiến của người phụ trách: Đồng ý tiếp nhận và xử lý.",LEFT,y)+30
        p.text("NGƯỜI LẬP PHIẾU",LEFT,y,470,align="center",bold=True,size=SMALL)
        p.text("XÁC NHẬN",650,y,475,align="center",bold=True,size=SMALL)
    elif name=="two_tables":
        y=p.heading("TỔNG HỢP KẾT QUẢ KIỂM TRA",100)
        y=p.text("1. Kết quả đợt đầu",LEFT,y,bold=True,label="paragraph_title")+14
        y=p.regular_table(y,[390,310,310],[["Khu vực","Đã xong","Còn lại"],["Phía bắc","24","6"],["Phía nam","31","9"],["Trung tâm","18","2"]])
        y=p.paragraphs(y,1,start=3)
        y=p.text("2. Kế hoạch đợt tiếp theo",LEFT,y,bold=True,label="paragraph_title")+14
        y=p.regular_table(y,[440,250,320],[["Nhiệm vụ","Số hồ sơ","Trạng thái"],["Rà soát danh mục","17","Đang thực hiện"],["Đối chiếu kết quả","34","Chờ xử lý"],["Bàn giao tài liệu","12","Đã lên lịch"]])
        y=p.paragraphs(y,3,start=4)
    elif name=="merged_table":
        y=p.heading("DANH MỤC NHÓM CÔNG VIỆC",100)
        y=p.paragraphs(y,1,start=5)
        cells=[(0,0,1,3,"TỔNG HỢP NHIỆM VỤ"),(1,0,1,1,"Nhóm"),(1,1,1,1,"Nội dung"),(1,2,1,1,"Kết quả"),
          (2,0,2,1,"Kiểm tra"),(2,1,1,1,"Kiểm tra danh mục"),(2,2,1,1,"Hoàn tất"),
          (3,1,1,1,"Kiểm tra hồ sơ bổ sung"),(3,2,1,1,"Đang thực hiện"),
          (4,0,2,1,"Bàn giao"),(4,1,1,1,"Chuẩn bị biên bản"),(4,2,1,1,"Đã lập"),
          (5,1,1,1,"Đối chiếu số liệu"),(5,2,1,1,"Chờ xác nhận")]
        y=p.table(y,[220,480,310],cells)
        y=p.paragraphs(y,2,start=1)
    elif name=="illustrated":
        y=p.heading("TỔNG QUAN KẾT QUẢ THEO DÕI",100)
        y=p.paragraphs(y,2,start=5)
        y=p.figure(280,y,680,280)
        y=p.text("Hình minh họa. Kết quả theo dõi qua năm đợt kiểm tra.",LEFT,y,size=SMALL,align="center",italic=True)+30
        y=p.paragraphs(y,2,start=2)
    elif name=="two_column":
        y=p.heading("BẢN TIN NỘI BỘ",100)
        y=p.paragraphs(y,1,start=1)
        a=p.text("TÌNH HÌNH CHUNG",LEFT,y,475,bold=True,label="paragraph_title",size=26)+14
        a=p.paragraphs(a,2,LEFT,475,start=2,size=25)
        b=p.text("KẾ HOẠCH TIẾP THEO",650,y,475,bold=True,label="paragraph_title",size=26)+14
        b=p.paragraphs(b,2,650,475,start=4,size=25)
        y=p.text("Thông tin bổ sung sẽ được cập nhật trong bản tin tuần sau.",LEFT,max(a,b)+28)
    elif name=="specification":
        y=p.heading("PHIẾU MÔ TẢ THIẾT BỊ",100)
        y=p.text("Thiết bị: Bộ ghi nhận dữ liệu M-24\nMã quản lý: TB-0426\nĐơn vị sử dụng: Nhóm đo lường và tổng hợp",LEFT,y)+26
        y=p.text("Thông số kỹ thuật",LEFT,y,bold=True,label="paragraph_title")+10
        y=p.regular_table(y,[385,315,310],[["Đại lượng","Giá trị","Đơn vị"],["Nguồn điện","12","V"],["Nhiệt độ làm việc","10 – 45","°C"],["Tần suất lấy mẫu","2,5","Hz"],["Sai số tối đa","± 0,5","%"]])
        y=p.text("Lưu ý sử dụng",LEFT,y,bold=True,label="paragraph_title")+10
        y=p.paragraphs(y,2,start=2)
    else: raise ValueError(name)
    assert y < H, (name,y)
    return p


CASES = [
    ("official_letter","administrative","dev"),("notice","administrative","dev"),
    ("report","prose","dev"),("meeting","administrative","holdout"),
    ("inventory","table","dev"),("comparison","table","dev"),
    ("request_form","form","holdout"),("two_tables","table","dev"),
    ("merged_table","table_merged","holdout"),("illustrated","visual","dev"),
    ("two_column","columns","holdout"),("specification","table","dev")
]


def distort(image,variant,seed):
    rng=np.random.default_rng(seed)
    if variant=="clean": return image
    arr=np.asarray(image).astype(np.float32)
    yy,xx=np.mgrid[:H,:W]
    if variant=="dim":
        fade=0.78+0.14*xx/W+0.07*np.sin(yy/H*np.pi)
        arr=arr*fade[:,:,None]+rng.normal(0,2.0,(H,W,1))
        im=Image.fromarray(np.uint8(np.clip(arr,0,255))).filter(ImageFilter.GaussianBlur(.8))
        return im.resize((930,1316),Image.Resampling.LANCZOS)
    if variant=="photo":
        background=np.empty((H+210,W+225,3),np.uint8)
        background[:]=[156,141,122]
        background=np.uint8(np.clip(background.astype(float)+rng.normal(0,3,background.shape[:2])[:,:,None],0,255))
        arr*= (0.85+0.13*yy/H-0.09*xx/W)[:,:,None]
        src=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
        dst=np.float32([[95,105],[W+92,45],[W+140,H+113],[55,H+150]])
        mat=cv2.getPerspectiveTransform(src,dst)
        shape=(background.shape[1],background.shape[0])
        warped=cv2.warpPerspective(np.uint8(np.clip(arr,0,255)),mat,shape)
        mask=cv2.warpPerspective(np.ones((H,W),np.uint8)*255,mat,shape)
        background[mask>0]=warped[mask>0]
        return Image.fromarray(background).filter(ImageFilter.GaussianBlur(.35))
    raise ValueError(variant)


def generate(dest):
    dest=Path(dest).resolve()
    dest.mkdir(parents=True,exist_ok=False)
    cases=[]
    for i,(name,family,split) in enumerate(CASES):
        p=make_page(i,name)
        ref={"blocks":p.blocks,"words":p.words,"text":"\n".join(b["text"] for b in p.blocks),
             "tables":p.tables,"visual_count":len(p.visuals),"expected_pages":1,
             "reference_size":[W,H]}
        truth=dest/"ground_truth"/(name+".json")
        truth.parent.mkdir(exist_ok=True)
        truth.write_text(json.dumps(ref,ensure_ascii=False,indent=2),encoding="utf-8")
        oracle=dest/"oracle"/(name+".json")
        oracle.parent.mkdir(exist_ok=True)
        oracle.write_text(json.dumps({"boxes":p.boxes},ensure_ascii=False,indent=2),encoding="utf-8")
        for j,variant in enumerate(("clean","dim","photo")):
            sid=f"{name}_{variant}"
            rel=f"images/{sid}."+("png" if variant=="clean" else "jpg")
            path=dest/rel; path.parent.mkdir(exist_ok=True)
            im=distort(p.image,variant,1000+i*3+j)
            im.save(path,**({"quality":75,"subsampling":0} if variant!="clean" else {}))
            cases.append({"id":sid,"template":name,"family":family,"split":split,"variant":variant,
                          "image":rel,"truth":f"ground_truth/{name}.json",
                          "sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                          "truth_sha256":hashlib.sha256(truth.read_bytes()).hexdigest(),
                          **({"oracle":f"oracle/{name}.json","oracle_sha256":hashlib.sha256(oracle.read_bytes()).hexdigest()} if variant=="clean" else {})})
    manifest={"schema_version":1,"description":"Original synthetic Vietnamese documents; no real data", "cases":cases}
    (dest/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Generated {len(cases)} images in {dest}")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("destination",type=Path)
    parser.add_argument("--font-dir",type=Path)
    args=parser.parse_args()
    if args.font_dir: os.environ["BENCHMARK_FONT_DIR"]=str(args.font_dir)
    generate(args.destination)
