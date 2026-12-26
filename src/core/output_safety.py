"""Output integrity: no stale results, accidental overwrites or partial DOCX."""
from pathlib import Path
import os
import tempfile
import xml.etree.ElementTree as ET
from zipfile import ZipFile

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"

def reserve_output_dir(root, stem):
    """Allocate atomically; existing conversions stay untouched."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if not stem or Path(stem).name != stem or stem in (".", ".."):
        raise ValueError("Invalid output stem")
    for i in range(1,100000):
        folder = root / (stem if i == 1 else f"{stem}_{i}")
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise RuntimeError("Cannot allocate a unique output directory")

def inspect_docx(path, *, require_content=True):
    """Verify container, readable XML and at least one real body element.
    This is not a layout, visual integrity or OCR accuracy test.
    """
    path = Path(path)
    with ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"DOCX contains corrupt part: {bad}")
        if not {"[Content_Types].xml", "_rels/.rels", "word/document.xml"} <= set(z.namelist()):
            raise ValueError("Missing mandatory DOCX parts")
        body = ET.fromstring(z.read("word/document.xml")).find(W+"body")
        if body is None:
            raise ValueError("DOCX has no document body")
        summary = {
            "text_characters": sum(len((node.text or "").strip()) for node in body.iter(W+"t")),
            "tables": sum(1 for _ in body.iter(W+"tbl")),
            "drawings": sum(1 for _ in body.iter(W+"drawing")),
            "equations": sum(1 for _ in body.iter(M+"oMath")),
        }
        if require_content and not any(summary.values()):
            raise ValueError("Không có nội dung nhận dạng được trong Word; kiểm tra ảnh và log.")
    return summary

def atomic_docx_save(doc, path):
    """Build and verify before publishing; previous file survives write failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd,name = tempfile.mkstemp(prefix=".img2word-", suffix=".docx", dir=str(path.parent))
    os.close(fd)
    temp = Path(name)
    try:
        doc.save(str(temp))
        inspect_docx(temp, require_content=True)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)
    return path

def require_fresh_target(output_dir, stem):
    path = Path(output_dir) / f"{stem}.docx"
    if path.exists():
        raise FileExistsError(f"Đã có bản Word tại {path}; chọn thư mục kết quả mới.")
    return path

def write_image(path, image):
    """Use Unicode-capable Python I/O instead of cv2.imwrite on Windows."""
    import cv2
    path = Path(path)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Cannot encode image: {path}")
    path.write_bytes(encoded.tobytes())
    return True

def validate_table_grid(table):
    """Reject malformed topology, never invent missing cell spans or content."""
    rows,cols=table["rows"],table["cols"]
    if int(rows)!=rows or int(cols)!=cols or rows<=0 or cols<=0:
        raise ValueError("Invalid table dimensions")
    occupied=set()
    for cell in table["cells"]:
        vals=[cell[k] for k in ("row","col","rowspan","colspan")]
        if any(int(v)!=v for v in vals):
            raise ValueError("Noninteger cell grid")
        r,c,rs,cs=map(int,vals)
        if min(r,c)<0 or min(rs,cs)<1 or r+rs>rows or c+cs>cols:
            raise ValueError("Cell outside table grid")
        slots={(a,b) for a in range(r,r+rs) for b in range(c,c+cs)}
        if slots&occupied:
            raise ValueError("Overlapping table cell spans")
        occupied.update(slots)
    if len(occupied)!=rows*cols:
        raise ValueError("Incomplete table grid")
