from __future__ import annotations

from html import escape


def build_upload_page(token: str) -> str:
    token_js = escape(token, quote=True)
    return f'''<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="theme-color" content="#2563eb">
<title>Img2Word - Gửi ảnh</title>
<style>
:root{{--bg:#f8fafc;--card:#fff;--text:#0f172a;--muted:#64748b;--blue:#2563eb;--blue2:#1d4ed8;--border:#e2e8f0;--green:#16a34a;--red:#dc2626}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif}}
.wrap{{max-width:720px;margin:0 auto;padding:20px 16px 40px}} .head{{padding:10px 2px 18px}} h1{{font-size:28px;margin:0 0 6px}} .sub{{color:var(--muted);font-size:14px}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:20px;padding:16px;box-shadow:0 8px 30px rgba(15,23,42,.05)}}
.actions{{display:grid;grid-template-columns:1fr 1fr;gap:10px}} .btn{{appearance:none;border:0;border-radius:14px;padding:14px 12px;font-size:16px;font-weight:700;cursor:pointer;text-align:center}}
.primary{{background:var(--blue);color:#fff}} .primary:active{{background:var(--blue2)}} .secondary{{background:#eff6ff;color:#1d4ed8}} .ghost{{background:#f1f5f9;color:#334155}} input[type=file]{{display:none}}
.hint{{margin:12px 2px 4px;color:var(--muted);font-size:13px;line-height:1.5}} .queueHead{{display:flex;justify-content:space-between;align-items:center;margin:18px 0 8px}}
.queueHead strong{{font-size:15px}} #count{{color:var(--muted);font-size:13px}} .empty{{padding:30px 10px;text-align:center;color:var(--muted);border:1px dashed var(--border);border-radius:14px}}
.item{{display:grid;grid-template-columns:64px 1fr auto;gap:10px;align-items:center;padding:9px 0;border-bottom:1px solid #f1f5f9}} .thumb{{width:64px;height:72px;object-fit:cover;border-radius:10px;background:#f1f5f9}}
.name{{font-size:13px;font-weight:700;word-break:break-word}} .meta{{font-size:12px;color:var(--muted);margin-top:4px}} .mini{{border:0;background:#f1f5f9;border-radius:9px;padding:7px 8px;margin-left:4px;font-size:14px}}
.upload{{margin-top:16px;width:100%}} .upload:disabled{{opacity:.45}} .progressWrap{{display:none;margin-top:12px}} .bar{{height:10px;background:#e2e8f0;border-radius:999px;overflow:hidden}} .fill{{height:100%;width:0;background:var(--blue);transition:width .15s}}
#status{{font-size:13px;margin-top:8px;color:var(--muted)}} .ok{{color:var(--green)!important}} .err{{color:var(--red)!important}} .privacy{{margin-top:14px;font-size:12px;color:var(--muted);text-align:center}}
@media(max-width:480px){{.actions{{grid-template-columns:1fr}}h1{{font-size:24px}}}}
</style>
</head>
<body>
<div class="wrap">
  <div class="head"><h1>Img2Word</h1><div class="sub">Gửi ảnh tài liệu trực tiếp về máy tính</div></div>
  <div class="card">
    <div class="actions">
      <label class="btn primary" for="cameraInput">📷 Chụp ảnh</label>
      <label class="btn secondary" for="galleryInput">🖼 Chọn nhiều ảnh</label>
      <input id="cameraInput" type="file" accept="image/*" capture="environment">
      <input id="galleryInput" type="file" accept="image/*" multiple>
    </div>
    <div class="hint">Bạn có thể chụp từng trang liên tiếp hoặc chọn nhiều ảnh trong thư viện. Dùng ↑ ↓ để chỉnh lại thứ tự trước khi gửi.</div>
    <div class="queueHead"><strong>Ảnh chờ gửi</strong><span id="count">0 ảnh</span></div>
    <div id="list"><div class="empty">Chưa có ảnh nào</div></div>
    <button id="uploadBtn" class="btn primary upload" disabled>⬆ Gửi ảnh về máy tính</button>
    <div id="progressWrap" class="progressWrap"><div class="bar"><div id="fill" class="fill"></div></div><div id="status">Đang chuẩn bị...</div></div>
  </div>
  <div class="privacy">🔒 Ảnh được gửi trong mạng nội bộ tới phiên Img2Word đang mở.</div>
</div>
<script>
const TOKEN = "{token_js}";
let files = [];
const cameraInput=document.getElementById('cameraInput'), galleryInput=document.getElementById('galleryInput');
const list=document.getElementById('list'), count=document.getElementById('count'), uploadBtn=document.getElementById('uploadBtn');
const progressWrap=document.getElementById('progressWrap'), fill=document.getElementById('fill'), statusEl=document.getElementById('status');
function fmt(n){{if(n<1024)return n+' B'; if(n<1048576)return (n/1024).toFixed(1)+' KB'; return (n/1048576).toFixed(1)+' MB'}}
function addFileList(fileList){{for(const f of fileList){{if(f.type && !f.type.startsWith('image/'))continue; files.push(f)}} render()}}

function canvasToJpeg(canvas, quality=0.96){{
 return new Promise((resolve,reject)=>{{canvas.toBlob(blob=>blob?resolve(blob):reject(new Error('Không tạo được JPEG')), 'image/jpeg', quality)}});
}}

async function normalizeCameraFile(file){{
 // Camera trên iPhone/Android đôi khi trả HEIC/HEIF/blob với metadata mà Pillow
 // phía PC không đọc giống ảnh chọn từ thư viện. Decode ngay trong browser rồi
 // gửi một JPEG chuẩn để server/pipeline luôn nhận được.
 let bitmap=null, width=0, height=0, drawSource=null;
 try{{
   if('createImageBitmap' in window){{
     try{{bitmap=await createImageBitmap(file, {{imageOrientation:'from-image'}})}}
     catch(_e){{bitmap=await createImageBitmap(file)}}
     width=bitmap.width;height=bitmap.height;drawSource=bitmap;
   }}else{{throw new Error('NO_BITMAP')}}
 }}catch(_e){{
   const url=URL.createObjectURL(file);
   try{{
     const img=await new Promise((resolve,reject)=>{{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(new Error('Trình duyệt không decode được ảnh camera'));im.src=url}});
     width=img.naturalWidth||img.width;height=img.naturalHeight||img.height;drawSource=img;
   }}finally{{URL.revokeObjectURL(url)}}
 }}
 if(!width||!height||!drawSource)throw new Error('Ảnh camera không có kích thước hợp lệ');

 // Ảnh 48MP quá lớn không giúp OCR tương ứng nhưng dễ vượt giới hạn canvas/RAM.
 // Chỉ giảm khi cạnh dài > 6000 px; ảnh camera phổ thông 12MP giữ nguyên.
 const MAX_SIDE=6000;
 const scale=Math.min(1, MAX_SIDE/Math.max(width,height));
 const outW=Math.max(1,Math.round(width*scale)), outH=Math.max(1,Math.round(height*scale));
 const canvas=document.createElement('canvas');canvas.width=outW;canvas.height=outH;
 const ctx=canvas.getContext('2d',{{alpha:false}});
 if(!ctx)throw new Error('Không tạo được canvas');
 ctx.fillStyle='#fff';ctx.fillRect(0,0,outW,outH);ctx.drawImage(drawSource,0,0,outW,outH);
 if(bitmap&&bitmap.close)bitmap.close();
 const blob=await canvasToJpeg(canvas,0.96);
 const base=(file.name||'camera').replace(/\\.[^.]+$/,'').replace(/[^a-zA-Z0-9_-]+/g,'_')||'camera';
 return new File([blob], base+'.jpg', {{type:'image/jpeg', lastModified:Date.now()}});
}}

cameraInput.addEventListener('change',async()=>{{
 const selected=Array.from(cameraInput.files||[]);cameraInput.value='';
 if(!selected.length)return;
 progressWrap.style.display='block';statusEl.className='';statusEl.textContent='Đang chuẩn hóa ảnh vừa chụp...';
 for(const f of selected){{
   try{{files.push(await normalizeCameraFile(f));statusEl.textContent='✓ Ảnh chụp đã sẵn sàng để gửi.'}}
   catch(err){{
     // Fallback giữ file gốc; server V2.1 còn có thêm bộ giải mã phía PC.
     files.push(f);statusEl.className='err';statusEl.textContent='Không đổi được JPEG trên điện thoại, sẽ thử gửi file gốc: '+(err&&err.message?err.message:err);
   }}
 }}
 render();
}});
galleryInput.addEventListener('change',()=>{{addFileList(galleryInput.files);galleryInput.value=''}});
function move(i,d){{const j=i+d;if(j<0||j>=files.length)return;[files[i],files[j]]=[files[j],files[i]];render()}}
function removeAt(i){{files.splice(i,1);render()}}
function render(){{count.textContent=files.length+' ảnh';uploadBtn.disabled=!files.length;if(!files.length){{list.innerHTML='<div class="empty">Chưa có ảnh nào</div>';return}} list.innerHTML='';files.forEach((f,i)=>{{
 const row=document.createElement('div');row.className='item'; const img=document.createElement('img');img.className='thumb';img.src=URL.createObjectURL(f);img.onload=()=>URL.revokeObjectURL(img.src);
 const mid=document.createElement('div');mid.innerHTML='<div class="name"></div><div class="meta"></div>';mid.querySelector('.name').textContent=(i+1)+'. '+f.name;mid.querySelector('.meta').textContent=fmt(f.size);
 const acts=document.createElement('div'); const up=document.createElement('button');up.className='mini';up.textContent='↑';up.onclick=()=>move(i,-1); const down=document.createElement('button');down.className='mini';down.textContent='↓';down.onclick=()=>move(i,1); const del=document.createElement('button');del.className='mini';del.textContent='✕';del.onclick=()=>removeAt(i);acts.append(up,down,del);row.append(img,mid,acts);list.appendChild(row);
 }})}}
uploadBtn.addEventListener('click',()=>{{if(!files.length)return;const fd=new FormData();files.forEach((f,i)=>fd.append('files',f,`${{String(i+1).padStart(3,'0')}}_${{f.name}}`));
 uploadBtn.disabled=true;progressWrap.style.display='block';fill.style.width='0%';statusEl.className='';statusEl.textContent='Đang gửi...';const xhr=new XMLHttpRequest();xhr.open('POST','/upload?token='+encodeURIComponent(TOKEN));
 xhr.upload.onprogress=e=>{{if(e.lengthComputable){{const p=Math.round(e.loaded/e.total*100);fill.style.width=p+'%';statusEl.textContent='Đang gửi '+p+'%'}}}};
 xhr.onload=()=>{{let data=null;try{{data=JSON.parse(xhr.responseText)}}catch(e){{}} if(xhr.status>=200&&xhr.status<300&&data&&data.ok){{fill.style.width='100%';statusEl.className='ok';statusEl.textContent='✓ Đã gửi '+data.saved.length+' ảnh. Bạn có thể tiếp tục chụp.';files=[];render()}}else{{statusEl.className='err';const detail=(data&&Array.isArray(data.rejected)&&data.rejected.length)?(' — '+data.rejected.join(' • ')):'';statusEl.textContent='Không gửi được: '+((data&&data.error)||xhr.statusText||'Lỗi không xác định')+detail;uploadBtn.disabled=false}}}};
 xhr.onerror=()=>{{statusEl.className='err';statusEl.textContent='Mất kết nối với máy tính.';uploadBtn.disabled=false}};xhr.send(fd)}});
</script>
</body></html>'''
