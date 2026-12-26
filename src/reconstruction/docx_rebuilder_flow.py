from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from statistics import median
from typing import Optional, List, Tuple

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, Twips

# Import từ layout_builder cục bộ của hệ thống
from src.core.output_safety import atomic_docx_save
from src.reconstruction.layout_builder import (
    CoordinateLayoutBuilder,
    DocumentLayout,
    LayoutConfig,
    LayoutItem,
    InlineBlock,
)
from src.reconstruction.document_structure import get_line_geometry, paragraph_groups, plain_line
from src.reconstruction.column_bands import ColumnBand, find_column_bands
from src.reconstruction.adaptive_geometry import estimate_page_geometry, median_pitch_pt, source_gap_pt
from src.reconstruction.layout_fidelity import apply_layout_fidelity_safe
from src.reconstruction.omml_math import (
    latex_to_omml,
    latex_to_linear_text,
    formula_backend_status,
)


@dataclass
class RebuildConfig:
    # =========================================================
    # PAGE
    # =========================================================
    page_width_mm: float = 210.0
    page_height_mm: float = 297.0
    margin_left_mm: float = 15.0
    margin_right_mm: float = 15.0
    margin_top_mm: float = 15.0
    margin_bottom_mm: float = 15.0
    fit_keep_aspect: bool = True

    # =========================================================
    # FONT
    # =========================================================
    font_name: str = "Times New Roman"
    font_size_pt: float = 12.0
    body_font_pt: float = 13.0
    paragraph_title_font_pt: float = 12.5
    doc_title_font_pt: float = 14.0
    figure_title_font_pt: float = 11.0
    header_font_pt: float = 11.0
    footer_font_pt: float = 10.0
    number_font_pt: float = 11.0
    formula_text_font_pt: float = 12.0
    adaptive_font: bool = True
    adaptive_font_min_pt: float = 8.0
    adaptive_font_max_pt: float = 18.0

    # =========================================================
    # ALIGNMENT & SPACING (CẢI TIẾN CHO ẢNH ĐIỆN THOẠI)
    # =========================================================
    # Sai số pixel cho phép để canh thẳng lề (snapping). 
    # Ví dụ: Dòng ở X=45 và X=70 sẽ bị ép về thẳng hàng với nhau.
    align_tolerance_px: float = 14.0 
    
    # Sử dụng dãn dòng dẻo của Word thay vì ép cứng
    use_smart_spacing: bool = True
    paragraph_space_before_pt: float = 6.0  # Khoảng cách giữa các đoạn
    paragraph_line_spacing_multiple: float = 1.15  # Dãn dòng chuẩn (như Word)

    # =========================================================
    # HORIZONTAL
    # =========================================================
    use_tab_stops: bool = False
    min_tab_gap_px: float = 15.0  # Tăng lên chút để tránh sinh tab thừa do ảnh lệch

    # =========================================================
    # HEADER RECONSTRUCTION
    # =========================================================
    enable_header_two_column: bool = True
    header_region_ratio: float = 0.18
    header_split_ratio: float = 0.50
    header_min_items_each_side: int = 2

    # =========================================================
    # FOOTER / SIGNATURE TWO-COLUMN RECONSTRUCTION (V4)
    # =========================================================
    enable_footer_two_column: bool = True
    footer_region_ratio: float = 0.76
    footer_split_ratio: float = 0.50
    footer_min_items_each_side: int = 2

    # =========================================================
    # FORMULA MODE
    # =========================================================
    formula_mode: str = "omml"  
    formula_fallback: str = "linear"

    # V16: merge ordinary text rows into editable paragraphs when geometry
    # supports it. Preserve strict line flow for ambiguous or specialized rows.
    # Không frame, không text box, không absolute-position object.
    strict_line_flow: bool = False
    normalize_content_geometry: bool = True
    preserve_header_top_gap: bool = True
    enable_body_column_bands: bool = True
    # V21: source-page mapping, source row pitch and minimum table row heights.
    enable_adaptive_page_geometry: bool = True
    # V23: guarded native Word grid and column formatting, after V22 reconstruction.
    enable_layout_fidelity: bool = True

    # =========================================================
    # TABLE
    # =========================================================
    table_cell_margin_mm: float = 1.0
    table_font_pt: float = 12.0
    table_line_spacing_multiple: float = 1.0
    bordered_table_line_size_eighth_pt: int = 4

    bold_labels: tuple[str, ...] = (
        "doc_title",
        "paragraph_title",
    )
    italic_labels: tuple[str, ...] = (
        "figure_title",
    )


def sanitize_text(text: str) -> str:
    if not text:
        return ""
    return "".join(ch for ch in text if ord(ch) >= 32 or ch in "\n\r\t")


class AbsoluteDocxRebuilder:
    def __init__(
        self,
        config: Optional[RebuildConfig] = None,
        layout_config: Optional[LayoutConfig] = None,
    ):
        self.cfg = config or RebuildConfig()
        self.layout_builder = CoordinateLayoutBuilder(layout_config)

        self._img_h = 1
        self._img_w = 1
        self._sx = 1.0
        self._sy = 1.0
        self._ox = 0.0
        self._oy = 0.0

        # Lưu trữ các mốc lề trái để tự động ép thẳng hàng (Snap grid)
        self._x_anchors: List[float] = []
        self._reference_text_height_px = None
        self.render_order: list[LayoutItem] = []
        self._source_left = 0.
        self._source_right = None
        self._content_width_tw = None
        self._line_geometry = {}
        self._body_left_px = None
        self._body_right_px = None
        self._header_gutter = None
        self._font_measure_cache = {}
        self.structure_report = []
        self.geometry_report = {}
        self._page_geometry = None
        self._flow_prev_bottom = None
        self._adaptive_body_pt = None
        self._adaptive_pitch = None

        # Equation backend mặc định là parser OMML nội bộ: không cần cài
        # Microsoft Word/Office và không cần MML2OMML.XSL trên máy chạy app.
        if self.cfg.formula_mode == "omml":
            status = formula_backend_status()
            print(
                "[WORD FORMULA] Native OMML backend: "
                f"{status.get('active_backend', 'builtin')} "
                "(Microsoft Word / MML2OMML.XSL not required)"
            )

    def _get_snapped_x(self, x_px: float) -> float:
        """Thuật toán ép thẳng lề (Snap): Gom các X gần nhau về chung 1 trục."""
        if not self.cfg.align_tolerance_px:
            return x_px
            
        for anchor in self._x_anchors:
            if abs(anchor - x_px) <= self.cfg.align_tolerance_px:
                return anchor
                
        # Nếu chưa có mốc nào đủ gần, tạo mốc mới
        self._x_anchors.append(x_px)
        self._x_anchors.sort()
        return x_px

    def build(
        self,
        image: np.ndarray,
        boxes: list[dict],
        output_path: str | Path,
        layout_debug_path: str | Path | None = None,
    ) -> Path:
        if image is None or image.size == 0:
            raise ValueError("Ảnh đầu vào không hợp lệ hoặc rỗng.")

        h, w = image.shape[:2]
        layout = self.layout_builder.build(
            boxes=boxes,
            image_width=w,
            image_height=h,
        )

        if layout_debug_path is not None:
            layout.save_debug_json(str(layout_debug_path))

        return self.build_from_layout(image, layout, output_path)

    def build_from_layout(
        self,
        image: np.ndarray,
        layout: DocumentLayout,
        output_path: str | Path,
    ) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        self._img_h, self._img_w = image.shape[:2]

        # V5: anchor chỉ có ý nghĩa trong đúng một trang.
        # Tránh trạng thái snap từ lần build trước ảnh hưởng lần build sau.
        self._x_anchors = []
        self._header_gutter = None

        items = list(layout.items)
        self.render_order = []
        self.structure_report = []
        self._source_left, self._source_right = 0., float(self._img_w)
        if self.cfg.normalize_content_geometry and items:
            left=max(0.,min(i.bbox[0] for i in items))
            right=min(float(self._img_w),max(i.bbox[2] for i in items))
            # Do not stretch small isolated text blocks to page width.
            if right-left>=self._img_w*.65:
                self._source_left,self._source_right=left,right
        self._line_geometry=get_line_geometry(image,items)
        body_heights = [
            g["glyph_height"] for i in items
            if plain_line(i) and self._img_h*.28 <= i.bbox[1] <= self._img_h*.70
            and (g:=self._line_geometry.get(id(i))) and g.get("glyph_height")
        ]
        self._reference_text_height_px = float(median(body_heights)) if len(body_heights)>=3 else None
        self._page_geometry = estimate_page_geometry(
            items, self._line_geometry, self._img_w, self._img_h,
            self.cfg.page_width_mm, self.cfg.page_height_mm,
        ) if self.cfg.enable_adaptive_page_geometry else None
        self._flow_prev_bottom = None
        self._adaptive_body_pt = None
        self._adaptive_pitch = None
        self.geometry_report = {"enabled": bool(self._page_geometry)}
        if self._page_geometry:
            self.geometry_report.update(self._page_geometry.as_dict())
            self._estimate_adaptive_typography(items)
        doc = Document()
        self._setup_page(doc)
        self._setup_default_font(doc)
        self._clear_default_paragraph(doc)

        consumed_ids: set[int] = set()
        column_bands = find_column_bands(items,self._img_w,self._img_h) if self.cfg.enable_body_column_bands else []
        column_ids = {id(i) for band in column_bands for i in band.items}

        if self.cfg.enable_header_two_column:
            header_items = self._collect_header_items(items)
            if header_items is not None and not any(id(i) in column_ids for side in header_items for i in side):
                left_items, right_items = header_items
                if self.cfg.preserve_header_top_gap:
                    top_y=min(i.bbox[1] for i in left_items+right_items)
                    if self._page_geometry:
                        gap=self._flow_gap(left_items+right_items)
                    else:
                        gap=top_y/self._img_h*self.cfg.page_height_mm*72/25.4-self.cfg.margin_top_mm*72/25.4
                    self._add_vertical_gap(doc,min(24.,max(0.,gap)))
                self._render_two_column_header(doc, image, left_items, right_items)
                if self._page_geometry:
                    self._advance_flow(left_items+right_items)
                self.render_order.extend(left_items + right_items)
                for item in left_items + right_items:
                    consumed_ids.add(id(item))

        footer_group = None
        footer_ids: set[int] = set()
        if self.cfg.enable_footer_two_column:
            footer_group = self._collect_footer_items(
                [item for item in items if id(item) not in consumed_ids]
            )
            if footer_group is not None and any(id(i) in column_ids for side in footer_group for i in side):
                footer_group = None
            if footer_group is not None:
                left_footer, right_footer = footer_group
                footer_ids = {id(item) for item in left_footer + right_footer}

        body_items=[i for i in items if id(i) not in consumed_ids and id(i) not in footer_ids]
        broad=[self._geom(i) for i in body_items if plain_line(i)
               and self._geom(i)[2]-self._geom(i)[0]>=.60*self._img_w]
        self._body_left_px=float(median([b[0] for b in broad])) if len(broad)>=3 else None
        self._body_right_px=float(median([b[2] for b in broad])) if len(broad)>=3 else None
        # Keep each column band as a unit, and only group text within
        # uninterrupted single-column spans. No grouping across a band.
        groups = []
        band_by_item={id(i):band for band in column_bands for i in band.items}
        emitted_bands=set()
        run=[]
        def flush_run():
            groups.extend([[i] for i in run] if self.cfg.strict_line_flow else
                          paragraph_groups(run,self._line_geometry,self._img_w))
            run.clear()
        for i in body_items:
            band=band_by_item.get(id(i))
            if band is None:
                run.append(i)
                continue
            flush_run()
            if id(band) not in emitted_bands:
                emitted_bands.add(id(band))
                groups.append(band)
        flush_run()
        for group in groups:
            if isinstance(group,ColumnBand):
                if self._page_geometry:
                    self._add_vertical_gap(doc,self._flow_gap(group.items))
                elif self.render_order:
                    previous_y=max(i.bbox[3] for i in self.render_order)
                    gap=group.bbox[1]-previous_y
                    if gap>4:
                        self._add_vertical_gap(doc,min(20.,max(0.,self._dy_pt(gap)*.7)))
                self._render_body_columns(doc,image,group)
                if self._page_geometry:
                    self._advance_flow(group.items)
                self.render_order.extend(group.items)
                self.structure_report.append({"kind":"body_columns","bbox":group.bbox,
                                              "gutter":group.gutter,"columns":[len(group.left),len(group.right)]})
                continue
            item=group[0]
            self.render_order.extend(group)
            if len(group)>1:
                self._render_body_paragraph(doc,image,group)
                self.structure_report.append({"kind":"paragraph","line_count":len(group),
                                              "bbox":[min(x.bbox[0] for x in group),group[0].bbox[1],
                                                      max(x.bbox[2] for x in group),group[-1].bbox[3]]})
            elif item.kind == "line" and item.line is not None:
                self._render_line(doc, image, item)
                self.structure_report.append({"kind":"line","bbox":item.bbox})
            elif item.kind == "table":
                self._render_table(doc, image, item)
                self.structure_report.append({"kind":"table","bbox":item.bbox})
            elif item.kind == "image":
                self._render_image_block(doc, image, item)
                self.structure_report.append({"kind":"image","bbox":item.bbox})
            if self._page_geometry:
                self._advance_flow(group)
        if footer_group is not None:
            first_y=min(i.bbox[1] for i in footer_group[0]+footer_group[1])
            last_y=max((i.bbox[3] for i in body_items),default=first_y)
            self._add_vertical_gap(doc,self._flow_gap(footer_group[0]+footer_group[1]) if self._page_geometry
                                   else min(24.,max(4.,self._dy_pt(first_y-last_y))))
            self._render_two_column_footer(doc,image,*footer_group)
            self.render_order.extend(footer_group[0]+footer_group[1])
            self.structure_report.append({"kind":"footer","columns":[len(footer_group[0]),len(footer_group[1])]})

        if self.cfg.enable_layout_fidelity and self._page_geometry:
            source_tables = [{"coordinate": list(i.bbox), "table": (i.source or {}).get("table") or {}}
                             for i in items if i.kind == "table"]
            doc, report = apply_layout_fidelity_safe(
                doc, image, layout.to_dict(), self.structure_report,
                self.geometry_report, source_tables, self.cfg.font_name)
            self.geometry_report["layout_fidelity_v23"] = report
            if report.get("error"):
                print("[V23 FORMAT FALLBACK]", report["error"])
        else:
            self.geometry_report["layout_fidelity_v23"] = {"enabled": False, "changes": []}
        atomic_docx_save(doc, output_path)
        return output_path

    def _setup_page(self, doc: Document) -> None:
        section = doc.sections[0]
        section.page_width = Mm(self.cfg.page_width_mm)
        section.page_height = Mm(self.cfg.page_height_mm)
        geom=self._page_geometry
        section.left_margin = Mm(geom.margin_left_mm if geom else self.cfg.margin_left_mm)
        section.right_margin = Mm(geom.margin_right_mm if geom else self.cfg.margin_right_mm)
        section.top_margin = Mm(geom.margin_top_mm if geom else self.cfg.margin_top_mm)
        section.bottom_margin = Mm(geom.margin_bottom_mm if geom else self.cfg.margin_bottom_mm)

        content_w_tw = section.page_width.twips - section.left_margin.twips - section.right_margin.twips
        content_h_tw = section.page_height.twips - section.top_margin.twips - section.bottom_margin.twips
        self._content_width_tw=content_w_tw

        sx = content_w_tw / max(1., (self._source_right or self._img_w)-self._source_left)
        sy = content_h_tw / max(1, self._img_h)
        # Content mapping uses the known printable width once. The old
        # image-to-content mapping applied page margins a second time.
        if geom:
            # Image coordinates describe the full page, including its margins.
            self._sx,self._sy=geom.sx_pt*20,geom.sy_pt*20
            self._ox=-section.left_margin.twips
            self._oy=-section.top_margin.twips
            self._source_left=section.left_margin.twips/self._sx
            self._source_right=(section.left_margin.twips+content_w_tw)/self._sx
        elif self.cfg.normalize_content_geometry:
            self._sx,self._sy=sx,sy
            self._ox=-self._source_left*sx
            self._oy=0.
        elif self.cfg.fit_keep_aspect:
            scale=min(sx,sy)
            self._sx=self._sy=scale
            self._ox=max(0.,(content_w_tw-self._img_w*scale)/2.)
            self._oy=max(0.,(content_h_tw-self._img_h*scale)/2.)
        else:
            self._sx,self._sy=sx,sy
            self._ox=self._oy=0.

    def _x_tw(self, x_px: float) -> int:
        return max(0,min(self._content_width_tw or 100000,int(round(self._ox+float(x_px)*self._sx))))

    def _dx_tw(self, px: float) -> int:
        return max(0, int(round(float(px) * self._sx)))

    def _dy_tw(self, px: float) -> int:
        return max(0, int(round(float(px) * self._sy)))

    def _dy_pt(self, px: float) -> float:
        return self._dy_tw(px) / 20.0

    def _collect_header_items(self, items: list[LayoutItem]):
        """Collect only the spatially coherent two-column band at page top.

        The old implementation consumed *every* line whose top happened to fall
        inside ``header_region_ratio``.  On short first pages, the first body
        heading can also fall inside that percentage and was therefore moved
        into the header table.  V13 treats ``header_region_ratio`` only as a
        search window, then finds the leading contiguous run independently in
        each column.  No document words, numbering, or language are inspected.
        """
        # Search beyond the legacy 18% window, but only keep the leading band
        # before a clear gap or a line spanning the column separator.
        top_limit = self._img_h * max(self.cfg.header_region_ratio, .32)
        split_x = self._img_w * self.cfg.header_split_ratio
        candidates = sorted([i for i in items if i.kind == "line" and i.line and i.bbox[1] <= top_limit],
                            key=lambda i:(i.bbox[1],i.bbox[0]))
        if len(candidates) < 4:
            return None
        heights = [max(1.,i.bbox[3]-i.bbox[1]) for i in candidates]
        med = float(median(heights))
        left, right = [], []
        bottom = candidates[0].bbox[1]
        for item in candidates:
            if item.bbox[1]-bottom > max(1.65*med,.025*self._img_h) and left and right:
                break
            # A centered/spanning heading after a left/right band starts the
            # body, even when its own bbox is narrower than the old threshold.
            midpoint=(item.bbox[0]+item.bbox[2])/2
            crosses=item.bbox[0]<split_x-.035*self._img_w and item.bbox[2]>split_x+.035*self._img_w
            centered=crosses and abs(midpoint-split_x)<.10*self._img_w
            if centered or (item.bbox[0] < split_x-.12*self._img_w and item.bbox[2] > split_x+.12*self._img_w):
                break
            side = left if (item.bbox[0]+item.bbox[2])/2 < split_x else right
            side.append(item)
            bottom=max(bottom,item.bbox[3])
        if len(left)<self.cfg.header_min_items_each_side or len(right)<self.cfg.header_min_items_each_side:
            return None
        left_edge=max(i.bbox[2] for i in left)
        right_edge=min(i.bbox[0] for i in right)
        if left_edge>right_edge+.025*self._img_w:
            # Tiled title boxes often extend across the gutter. Accept such
            # an overlap only with two title groups and independently aligned,
            # non-overlapping left/right anchor lines lower in the same band.
            def is_title(i):
                return any(b.label in {"doc_title","paragraph_title","header"} for b in i.line.blocks)
            if not (any(is_title(i) for i in left) and any(is_title(i) for i in right)):
                return None
            if left_edge-right_edge>.15*self._img_w:
                return None
            anchors=[]
            for a in left:
                for b in right:
                    if is_title(a) or is_title(b):
                        continue
                    if a.bbox[2]+.012*self._img_w>b.bbox[0]:
                        continue
                    if min(a.bbox[3],b.bbox[3])<max(a.bbox[1],b.bbox[1]):
                        continue
                    gutter=(a.bbox[2]+b.bbox[0])/2
                    if abs(gutter-split_x)<=.12*self._img_w:
                        anchors.append(gutter)
            if not anchors:
                return None
            self._header_gutter=float(median(anchors))
        if abs(min(i.bbox[1] for i in left)-min(i.bbox[1] for i in right))>max(2*med,.04*self._img_h):
            return None
        return left,right

    def _column_widths(self, left, right, gutter_override=None):
        """Estimate the gutter, not a fixed 48/52 split; keep a useful minimum."""
        left_edge=max(i.bbox[2] for i in left)
        right_edge=min(i.bbox[0] for i in right)
        gutter=(left_edge+right_edge)/2 if gutter_override is None else gutter_override
        total=self._content_width_tw or self._dx_tw(self._img_w)
        ratio=max(.28,min(.65,self._x_tw(gutter)/max(1,total)))
        left_tw=round(total*ratio)
        return total,left_tw

    def _render_body_columns(self,doc,image,band):
        """Editable borderless cells keep the two lanes independent.
        Use only for strongly supported bands, not arbitrary page blocks.
        """
        total=self._content_width_tw
        split=max(round(total*.25),min(round(total*.75),self._x_tw(band.gutter)))
        table=doc.add_table(rows=1,cols=2)
        table.autofit=False
        self._set_table_layout_fixed(table)
        self._set_table_borders(table,0)
        self._set_table_width(table,total)
        for index,(items,width_tw,offset,origin,end) in enumerate((
             (band.left,split,0,self._source_left,band.gutter),
             (band.right,total-split,split,band.gutter,self._source_right))):
            table.columns[index].width=Twips(width_tw)
            cell=table.cell(0,index)
            self._set_cell_width(cell,width_tw)
            self._set_cell_margins(cell,0)
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
            groups=[[i] for i in items] if self.cfg.strict_line_flow else paragraph_groups(
                items,self._line_geometry,max(1,end-origin))
            previous=None
            for k,group in enumerate(groups):
                p=cell.paragraphs[0] if k==0 else cell.add_paragraph()
                self._reset_paragraph(p)
                first=group[0]
                geoms=[self._geom(i) for i in group]
                base_left=min(g[0] for g in geoms)
                base_right=max(g[2] for g in geoms)
                left=max(0,min(width_tw-1,self._x_tw(base_left)-offset))
                right=max(0,min(width_tw-left-1,offset+width_tw-self._x_tw(base_right)))
                if len(group)>1:
                    p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
                    p.paragraph_format.right_indent=Twips(right)
                    p.paragraph_format.first_line_indent=Twips(min(width_tw-left-right-1,
                        self._dx_tw(max(0,geoms[0][0]-base_left))))
                else:
                    p.alignment=WD_ALIGN_PARAGRAPH.LEFT
                    # Keep a small gutter even on long text. Let ordinary lines
                    # wrap in their own cell rather than overflowing its edge.
                    p.paragraph_format.right_indent=Twips(min(right,60))
                p.paragraph_format.left_indent=Twips(left)
                p.paragraph_format.line_spacing=self.cfg.paragraph_line_spacing_multiple
                gap=first.bbox[1]-(previous if previous is not None else band.bbox[1])
                p.paragraph_format.space_before=Pt(min(14.,max(0.,self._dy_pt(gap)*.7)))
                for n,item in enumerate(group):
                    if item.kind=="image":
                        self._append_crop_image(p,image,item.bbox,max_width_tw=max(1,width_tw-left-right))
                    elif item.line:
                        if n:
                            p.add_run(" ").font.size=Pt(self.cfg.body_font_pt)
                        self._render_blocks_into_paragraph(p,image,item.line.blocks,item.bbox[0],True,
                            font_override=self.cfg.body_font_pt if plain_line(item) else None)
                previous=max(i.bbox[3] for i in group)

    def _render_two_column_header(self, doc: Document, image: np.ndarray, left_items: list[LayoutItem], right_items: list[LayoutItem]) -> None:
        table = doc.add_table(rows=1, cols=2)
        table.autofit = False
        self._set_table_layout_fixed(table)
        self._set_table_borders(table, 0)

        total_tw, left_tw = self._column_widths(left_items, right_items, self._header_gutter)
        self._set_table_width(table, total_tw)
        table.columns[0].width = Twips(left_tw)
        table.columns[1].width = Twips(max(1, total_tw-left_tw))
        self._set_cell_width(table.cell(0, 0), left_tw)
        self._set_cell_width(table.cell(0, 1), max(1, total_tw - left_tw))
        self._set_cell_margins(table.cell(0, 0), 0.0)
        self._set_cell_margins(table.cell(0, 1), 0.0)

        title_fonts=[]
        for side_items,width in ((left_items,left_tw),(right_items,total_tw-left_tw)):
            for item in side_items:
                if any(b.label=="doc_title" for b in item.line.blocks):
                    title_fonts.append(self._fit_text_pt(self._item_plain_text(item),self._header_row_font(item),
                                                         width/20-4,bold=True,min_pt=9.5))
        common_title_pt=min(title_fonts) if title_fonts else None

        for cell, side_items, align in ((table.cell(0, 0), left_items, WD_ALIGN_PARAGRAPH.CENTER), (table.cell(0, 1), right_items, WD_ALIGN_PARAGRAPH.CENTER)):
            cell.text = ""
            cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.TOP
            previous_bottom=None
            for idx, item in enumerate(side_items):
                p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
                self._reset_paragraph(p)
                p.alignment = align
                if previous_bottom is not None:
                    p.paragraph_format.space_before=Pt(min(10.,max(0.,self._dy_pt(item.bbox[1]-previous_bottom)*.6)))
                previous_bottom=item.bbox[3]
                p.paragraph_format.line_spacing=1.0
                size=self._header_row_font(item)
                is_title=any(b.label=="doc_title" for b in item.line.blocks)
                if is_title and common_title_pt is not None:
                    size=common_title_pt
                else:
                    size=self._fit_text_pt(self._item_plain_text(item),size,cell.width.pt-4,
                                           bold=any(b.label in self.cfg.bold_labels for b in item.line.blocks),min_pt=9.5)
                self._render_blocks_into_paragraph(p, image, item.line.blocks, line_x1=item.bbox[0], ignore_horizontal_position=True,
                                                   font_override=size)

        self.structure_report.append({"kind":"header","columns":[len(left_items),len(right_items)]})
        after = doc.add_paragraph()
        self._reset_paragraph(after)
        after.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        after.paragraph_format.line_spacing = Pt(2)
        after.add_run("\u200b").font.size = Pt(1)

    def _item_plain_text(self, item: LayoutItem) -> str:
        if item.kind != "line" or item.line is None:
            return ""

        values = []
        for block in item.line.blocks:
            if block.kind == "text" and block.text:
                values.append(str(block.text))

        return " ".join(values).strip()

    def _footer_has_signature_context(
        self,
        left_items: list[LayoutItem],
        right_items: list[LayoutItem],
    ) -> bool:
        """
        Footer 2 cột chỉ được dùng khi vùng cuối trang thật sự giống
        "Nơi nhận | chữ ký / chức danh".

        Footer grouping must be semantic/spatial rather than based only on a
        bottom-page percentage; ordinary body text can legitimately extend
        deep into the page.
        """

        all_items = left_items + right_items

        # Văn bản hành chính có con dấu/chữ ký dạng image:
        # đây là bằng chứng mạnh nhất.
        if any(item.kind == "image" for item in all_items):
            return True

        left_text = " ".join(
            self._item_plain_text(item)
            for item in left_items
        ).lower()

        right_text = " ".join(
            self._item_plain_text(item)
            for item in right_items
        ).lower()

        receiver_keywords = (
            "nơi nhận",
            "lưu:",
            "lưu ",
        )

        signature_keywords = (
            "trưởng",
            "phó",
            "giám đốc",
            "chủ tịch",
            "người ký",
            "ký tên",
            "thủ trưởng",
        )

        has_receiver = any(
            keyword in left_text
            for keyword in receiver_keywords
        )
        has_signature = any(
            keyword in right_text
            for keyword in signature_keywords
        )

        return has_receiver and has_signature

    def _footer_has_two_column_geometry(self, left, right, all_items):
        """A compact bottom band separated from body by whitespace.

        Keywords alone cannot identify a footer; geometry must support the
        split. Reject continuous two-column body text with no section break.
        """
        if not left or not right:
            return False
        group=left+right
        min_y=min(i.bbox[1] for i in group)
        max_y=max(i.bbox[3] for i in group)
        if max_y-min_y>self._img_h*.32:
            return False
        if max(i.bbox[2] for i in left)>min(i.bbox[0] for i in right)+self._img_w*.025:
            return False
        line_heights=[i.bbox[3]-i.bbox[1] for i in group if i.kind=="line"]
        med=float(median(line_heights)) if line_heights else self._img_h*.018
        if abs(min(i.bbox[1] for i in left)-min(i.bbox[1] for i in right))>max(2*med,.045*self._img_h):
            return False
        ids={id(i) for i in group}
        prior=[i for i in all_items if id(i) not in ids and i.bbox[1]<min_y]
        if not prior:
            return False
        gap=min_y-max(i.bbox[3] for i in prior)
        return gap>=max(.70*med,.009*self._img_h)

    def _collect_footer_items(self, items: list[LayoutItem]):
        # Start from the lower half: photographed pages may have a large blank
        # bottom margin, so the signature is not necessarily below 76%.
        split_x=self._img_w*self.cfg.footer_split_ratio
        bottom_limit=self._img_h*min(self.cfg.footer_region_ratio,.52)
        possible=sorted([i for i in items if i.kind in {"line","image"} and i.bbox[1]>=bottom_limit],
                        key=lambda i:(i.bbox[1],i.bbox[0]))
        for start in sorted({i.bbox[1] for i in possible}):
            band=[i for i in possible if i.bbox[1]>=start]
            # Do not pull a footer containing a genuine table out of the flow.
            if any(i.kind=="table" and i.bbox[3]>start for i in items):
                continue
            left=[i for i in band if (i.bbox[0]+i.bbox[2])/2<split_x]
            right=[i for i in band if (i.bbox[0]+i.bbox[2])/2>=split_x]
            if len(left)<self.cfg.footer_min_items_each_side:
                continue
            if len(right)<self.cfg.footer_min_items_each_side and not (right and any(i.kind=="image" for i in right)):
                continue
            if self._footer_has_two_column_geometry(left,right,items):
                return left,right
        return None

    def _render_two_column_footer(
        self,
        doc: Document,
        image: np.ndarray,
        left_items: list[LayoutItem],
        right_items: list[LayoutItem],
    ) -> None:
        table = doc.add_table(rows=1, cols=2)
        table.autofit = False
        self._set_table_layout_fixed(table)
        self._set_table_borders(table, 0)

        total_tw, left_tw = self._column_widths(left_items, right_items)
        self._set_table_width(table, total_tw)
        table.columns[0].width = Twips(left_tw)
        table.columns[1].width = Twips(max(1, total_tw-left_tw))
        self._set_cell_width(table.cell(0, 0), left_tw)
        self._set_cell_width(table.cell(0, 1), max(1, total_tw - left_tw))
        self._set_cell_margins(table.cell(0, 0), 0.0)
        self._set_cell_margins(table.cell(0, 1), 0.0)

        self._render_items_into_cell(
            table.cell(0, 0),
            image,
            left_items,
            line_alignment=WD_ALIGN_PARAGRAPH.LEFT,
            max_image_width_tw=max(1, left_tw - 120),
        )
        self._render_items_into_cell(
            table.cell(0, 1),
            image,
            right_items,
            line_alignment=WD_ALIGN_PARAGRAPH.CENTER,
            max_image_width_tw=max(
                1,
                total_tw - left_tw - 120,
            ),
        )

    def _render_items_into_cell(
        self,
        cell,
        image: np.ndarray,
        items: list[LayoutItem],
        line_alignment,
        max_image_width_tw: int | None = None,
    ) -> None:
        cell.text = ""
        paragraph_index = 0

        for item in items:
            p = cell.paragraphs[0] if paragraph_index == 0 else cell.add_paragraph()
            paragraph_index += 1
            self._reset_paragraph(p)
            p.alignment = line_alignment

            if item.kind == "line" and item.line is not None:
                self._render_blocks_into_paragraph(
                    p,
                    image,
                    item.line.blocks,
                    line_x1=item.bbox[0],
                    ignore_horizontal_position=True,
                    font_override=self.cfg.footer_font_pt,
                )
                p.paragraph_format.line_spacing=1.0
            elif item.kind == "image":
                self._append_crop_image(
                    p,
                    image,
                    item.bbox,
                    transparent_ink=False,
                    max_width_tw=max_image_width_tw,
                )

    def _geom(self,item):
        return self._line_geometry.get(id(item),{}).get("bbox",item.bbox)

    def _header_row_font(self,item):
        labels={b.label for b in item.line.blocks if b.kind=="text"}
        if "doc_title" in labels:
            return min(self.cfg.doc_title_font_pt,13.)
        if "paragraph_title" in labels:
            return min(self.cfg.paragraph_title_font_pt,12.)
        return self.cfg.header_font_pt

    def _add_vertical_gap(self,doc,points):
        if points<=0:return
        p=doc.add_paragraph()
        self._reset_paragraph(p)
        p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.EXACTLY
        p.paragraph_format.line_spacing=Pt(1)
        p.paragraph_format.space_after=Pt(points)
        p.add_run("\u00a0").font.size=Pt(1)

    def _body_pt(self):
        return self._adaptive_body_pt if self._adaptive_body_pt is not None else self.cfg.body_font_pt

    def _estimate_adaptive_typography(self,items):
        sizes=[]
        for item in items:
            if not plain_line(item):
                continue
            text=self._item_plain_text(item)
            g=self._line_geometry.get(id(item),{})
            if len(text)<25 or not g.get("glyph_height"):
                continue
            b=g["bbox"]
            if b[2]-b[0] < self._img_w*.4:
                continue
            unit=self._measure_text_units(text)
            if unit:
                size=(b[2]-b[0])*self._page_geometry.sx_pt/unit
                if 7<=size<=22:
                    sizes.append(size)
        self._adaptive_body_pt=max(9.5,min(16.,float(median(sizes))*0.98)) if len(sizes)>=4 else self.cfg.body_font_pt
        # Median pitch within reliable same-region runs; cross-group gaps excluded.
        from src.reconstruction.document_structure import region_key
        gaps=[]
        for a,b in zip(items,items[1:]):
            if plain_line(a) and plain_line(b) and region_key(a) is not None and region_key(a)==region_key(b):
                d=(self._geom(b)[1]-self._geom(a)[1])*self._page_geometry.sy_pt
                if self._adaptive_body_pt*.84<=d<=self._adaptive_body_pt*1.9:
                    gaps.append(d)
        self._adaptive_pitch=max(self._adaptive_body_pt*1.06,min(self._adaptive_body_pt*1.8,
            float(median(gaps)) if gaps else self._adaptive_body_pt*1.22))
        self.geometry_report.update(body_font_pt=self._adaptive_body_pt,body_pitch_pt=self._adaptive_pitch,
                                    font_evidence_lines=len(sizes),pitch_evidence=len(gaps))

    def _flow_gap(self,items):
        top=min(self._geom(i)[1] for i in items)
        return source_gap_pt(top,self._flow_prev_bottom,self._page_geometry.sy_pt,
                             self._page_geometry.margin_top_mm,self._body_pt())

    def _advance_flow(self,items):
        bottom=max(self._geom(i)[3] for i in items)
        self._flow_prev_bottom=bottom if self._flow_prev_bottom is None else max(bottom,self._flow_prev_bottom)

    def _apply_source_pitch(self,p,group,font):
        pitch=median_pitch_pt([self._geom(i) for i in group],self._page_geometry.sy_pt,font,self._adaptive_pitch)
        p.paragraph_format.line_spacing=Pt(pitch)
        p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.AT_LEAST

    def _render_body_paragraph(self,doc,image,group):
        p=doc.add_paragraph()
        self._reset_paragraph(p)
        p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
        geoms=[self._geom(i) for i in group]
        local_left=float(median([b[0] for b in geoms[1:]]))
        base_left=self._body_left_px if self._body_left_px is not None else local_left
        base_right=self._body_right_px if self._body_right_px is not None else max(b[2] for b in geoms)
        left_tw=self._x_tw(base_left)
        right_tw=max(0,(self._content_width_tw or self._dx_tw(self._img_w))-self._x_tw(base_right))
        p.paragraph_format.left_indent=Twips(left_tw)
        p.paragraph_format.right_indent=Twips(right_tw)
        first_indent=max(0.,min(.12*self._img_w,geoms[0][0]-local_left))
        p.paragraph_format.first_line_indent=Twips(self._dx_tw(first_indent))
        font=self._body_pt()
        if self._page_geometry:
            # Keep physical source rows inside ONE editable paragraph. Soft breaks,
            # rather than rewrapping into fewer lines, preserve row order and height.
            # Keep a small width reserve against renderer/font substitution.
            right_tw=max(0,right_tw-60)
            p.paragraph_format.right_indent=Twips(right_tw)
            p.alignment=WD_ALIGN_PARAGRAPH.LEFT
            room=max(1.,(self._content_width_tw-left_tw-right_tw)/20)
            font=min([font]+[self._fit_text_pt(self._item_plain_text(item),font,
                max(1.,room-(self._dx_tw(first_indent)/20 if idx==0 else 0.)),min_pt=9.5)
                for idx,item in enumerate(group)])
            self._apply_source_pitch(p,group,font)
            p.paragraph_format.space_before=Pt(self._flow_gap(group))
        else:
            p.paragraph_format.space_before=Pt(min(10.,max(3.,self._dy_pt(group[0].gap_before_px)*.8)))
            p.paragraph_format.line_spacing=self.cfg.paragraph_line_spacing_multiple
        for idx,item in enumerate(group):
            if idx:
                r=p.add_run()
                r.font.size=Pt(font)
                if self._page_geometry:
                    r.add_break(WD_BREAK.LINE)
                else:
                    r.text=" "
            self._render_blocks_into_paragraph(p,image,item.line.blocks,item.bbox[0],True,
                                              font_override=font)

    def _render_line(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        if not item.line or not item.line.blocks: return
        p=doc.add_paragraph()
        self._reset_paragraph(p)
        bbox=self._geom(item)
        raw_x1=min(block.bbox[0] for block in item.line.blocks)
        # Text extent is measured from ink; formulas retain the original bbox.
        snapped_x=bbox[0] if plain_line(item) else self._get_snapped_x(raw_x1)
        p.paragraph_format.left_indent=Twips(self._x_tw(snapped_x))
        p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.MULTIPLE
        p.paragraph_format.line_spacing=self.cfg.paragraph_line_spacing_multiple if self.cfg.use_smart_spacing else 1.
        if item.gap_before_px>4:
            p.paragraph_format.space_before=Pt(min(14.,max(0.,self._dy_pt(item.gap_before_px)*.7)))
        has_text=all(b.kind=="text" for b in item.line.blocks)
        # Never estimate body font from padded/merged OCR row height.
        font=self._body_pt() if plain_line(item) else None
        if has_text and font is None and len({b.label for b in item.line.blocks})==1:
            font=self._font_size_for_label(item.line.blocks[0].label)
        if self._page_geometry:
            p.paragraph_format.space_before=Pt(self._flow_gap([item]))
            if has_text:
                fs=font or self._body_pt()
                text=self._item_plain_text(item)
                unit=self._measure_text_units(text,bold=any(b.label in self.cfg.bold_labels for b in item.line.blocks))
                # Infer heading size from actual source width, never from padded row height.
                if unit and not plain_line(item):
                    fs=max(fs*.85,min(fs*1.25,(bbox[2]-bbox[0])*self._page_geometry.sx_pt/unit))
                font=self._fit_text_pt(text,fs,max(1.,(self._content_width_tw-self._x_tw(snapped_x))/20),
                                       bold=any(b.label in self.cfg.bold_labels for b in item.line.blocks),min_pt=9.5)
                self._apply_source_pitch(p,[item],font)
                if any(b.label=="doc_title" for b in item.line.blocks) and abs((bbox[0]+bbox[2])/2-self._img_w/2)<self._img_w*.08:
                    p.paragraph_format.left_indent=Twips(0)
                    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        self._render_blocks_into_paragraph(p,image,item.line.blocks,raw_x1,False,font_override=font)

    def _render_blocks_into_paragraph(self, p, image: np.ndarray, blocks: list[InlineBlock], line_x1: float, ignore_horizontal_position: bool, font_override=None) -> None:
        previous_x2: float | None = None

        for index, block in enumerate(blocks):
            x1, y1, x2, y2 = block.bbox

            if index > 0:
                gap_px = max(0.0, x1 - (previous_x2 or x1))
                if ignore_horizontal_position:
                    if gap_px > 0: p.add_run(" ")
                elif self.cfg.use_tab_stops and gap_px >= self.cfg.min_tab_gap_px:
                    relative_x_px = max(0.0, x1 - line_x1)
                    p.paragraph_format.tab_stops.add_tab_stop(Twips(self._dx_tw(relative_x_px)))
                    p.add_run("\t")
                elif gap_px > 0:
                    # V6: line-flow thuần. Khoảng cách X chỉ quyết định có cần
                    # một space hay không; không dùng tab/frame để ép tọa độ.
                    p.add_run(" ")

            if block.kind == "formula":
                self._append_formula(p, image, block)
            else:
                run = p.add_run(sanitize_text(block.text))
                self._style_run(run, block.label)
                if font_override is not None:
                    run.font.size=Pt(font_override)
            previous_x2 = x2

    def _append_formula(self, paragraph, image: np.ndarray, block: InlineBlock) -> None:
        latex = sanitize_text(block.latex or "").strip()
        if not latex:
            return

        if self.cfg.formula_mode == "omml":
            try:
                # Ép dùng backend nội bộ để file DOCX được tạo giống nhau trên
                # máy có Word và máy không có Word.
                omml = latex_to_omml(latex, prefer_office=False)
                if omml is not None:
                    # m:oMath được append trực tiếp vào paragraph => inline math,
                    # không tạo frame/textbox và không tạo paragraph riêng.
                    paragraph._p.append(omml)
                    return
            except Exception as exc:
                print(f"[WORD FORMULA WARNING] OMML conversion failed: {exc}")

        # Fallback chỉ dùng text đã linearize. Tuyệt đối KHÔNG dùng ``or latex``
        # vì đó là nguồn làm raw LaTeX như "\begin{array}" rò vào Word.
        linear = latex_to_linear_text(latex)
        if not linear:
            return
        run = paragraph.add_run(f" {linear} ")
        self._style_run(run, "formula")

    def _render_image_block(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        p = doc.add_paragraph()
        self._reset_paragraph(p)
        p.paragraph_format.space_before = Pt(self._flow_gap([item]) if self._page_geometry else 6.0)
        
        snapped_x = self._get_snapped_x(item.bbox[0])
        left=self._x_tw(snapped_x)
        p.paragraph_format.left_indent = Twips(left)
        self._append_crop_image(p,image,item.bbox,transparent_ink=False,
                                max_width_tw=max(1,self._content_width_tw-left))

    def _append_crop_image(
        self,
        paragraph,
        image: np.ndarray,
        bbox,
        transparent_ink: bool = False,
        max_width_tw: int | None = None,
    ) -> bool:
        crop = self._crop(image, bbox)
        if crop is None: return False
        data = self._encode_png(crop, transparent_ink=transparent_ink)
        if data is None: return False

        width_tw=self._dx_tw(bbox[2]-bbox[0])
        height_tw=int(round(width_tw*(bbox[3]-bbox[1])/max(1.,bbox[2]-bbox[0])))
        if max_width_tw is not None and width_tw>max_width_tw:
            ratio=max_width_tw/max(1,width_tw)
            width_tw=max_width_tw
            height_tw=max(1,round(height_tw*ratio))

        run = paragraph.add_run()
        run.add_picture(
            BytesIO(data),
            width=Twips(max(1, width_tw)),
            height=Twips(max(1, height_tw)),
        )
        return True

    def _measure_text_units(self,text,bold=False):
        """Fit a short source line without forcing text into an exact-height box.
        Use available fonts for width estimation, not a hard-coded character count.
        If metrics are unavailable, ordinary Word wrapping remains the fallback.
        """
        if not text:
            return None
        try:
            from PIL import ImageFont
            import os
            base=Path(os.environ.get("WINDIR",r"C:\Windows"))/"Fonts"
            family=self.cfg.font_name.casefold()
            if "arial" in family:
                windows="arialbd.ttf" if bold else "arial.ttf"
                linux="LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"
            else:
                windows="timesbd.ttf" if bold else "times.ttf"
                linux="LiberationSerif-Bold.ttf" if bold else "LiberationSerif-Regular.ttf"
            key=(family,bool(bold))
            if key not in self._font_measure_cache:
                font=None
                candidates=[str(base/windows),"/usr/share/fonts/truetype/liberation/"+linux,
                            "/usr/share/fonts/truetype/liberation2/"+linux,linux]
                for path in candidates:
                    try:
                        font=ImageFont.truetype(path,100)
                        break
                    except OSError:
                        continue
                self._font_measure_cache[key]=font
            font=self._font_measure_cache[key]
            if font is None:
                return None
            length=max(font.getlength(t) for t in text.splitlines())/100.0
            if length<=0:
                return None
            return length
        except Exception:
            return None

    def _fit_text_pt(self,text,font_pt,available_pt,bold=False,min_pt=10.0):
        length=self._measure_text_units(text,bold)
        if not length or available_pt<=0:
            return font_pt
        fitted=min(font_pt,available_pt/(length*1.03))
        return min(font_pt,max(min_pt,int(fitted*2)/2))

    def _render_table(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        structure = (item.source or {}).get("table") or {}
        rows, cols = int(structure.get("rows") or 0), int(structure.get("cols") or 0)
        if rows <= 0 or cols <= 0:
            self._render_image_block(doc, image, item)
            return

        # Do not insert a full-sized default paragraph before a table.
        # Source gap is represented by a compact spacer only.
        self._add_vertical_gap(doc,self._flow_gap([item]) if self._page_geometry
                               else min(7.,max(2.,self._dy_pt(item.gap_before_px)*.45)))
        table = doc.add_table(rows=rows, cols=cols)
        table.autofit = False
        self._set_table_layout_fixed(table)

        tx1, ty1, tx2, ty2 = map(float, item.bbox)
        # Bảng cũng nên bắt thẳng hàng lề trái
        snapped_tx1 = self._get_snapped_x(tx1)
        indent=self._x_tw(snapped_tx1)
        self._set_table_indent(table,indent)
        requested=max(1,self._dx_tw(tx2-tx1))
        table_width=max(1,min((self._content_width_tw or requested)-indent,requested))
        self._set_table_width(table,table_width)

        self._set_table_borders(table, 0 if "borderless" in str(structure.get("mode") or "").lower() else self.cfg.bordered_table_line_size_eighth_pt)

        cells = structure.get("cells") or []
        x_edges, y_edges = self._infer_grid_edges(item.bbox, rows, cols, cells)
        if self._page_geometry and structure.get("span_reliable") and all(b>a for a,b in zip(y_edges,y_edges[1:])):
            for r,(y0,y1) in enumerate(zip(y_edges,y_edges[1:])):
                # Row height is a minimum, never exact; content may expand.
                table.rows[r].height=Twips(max(1,self._dy_tw((y1-y0)*.96)))
                table.rows[r].height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST

        # Set tblGrid AND every cell before merging. Word otherwise sees
        # the default equal-width grid and can undo the detected proportions.
        edges=[round(table_width*(x-tx1)/max(1.,tx2-tx1)) for x in x_edges]
        widths=[max(1,b-a) for a,b in zip(edges,edges[1:])]
        for c,width in enumerate(widths):
            table.columns[c].width=Twips(width)
            for r in range(rows):
                self._set_cell_width(table.cell(r,c),width)

        merged_cells = set()
        for cell_data in sorted(cells, key=lambda c: (int(c.get("row", 0)), int(c.get("col", 0)))):
            r, c = int(cell_data.get("row", 0)), int(cell_data.get("col", 0))
            rs, cs = max(1, int(cell_data.get("rowspan", 1))), max(1, int(cell_data.get("colspan", 1)))
            if 0 <= r < rows and 0 <= c < cols and (rs > 1 or cs > 1):
                r2, c2 = min(rows - 1, r + rs - 1), min(cols - 1, c + cs - 1)
                key = (r, c, r2, c2)
                if key not in merged_cells:
                    try:
                        table.cell(r, c).merge(table.cell(r2, c2))
                        merged_cells.add(key)
                    except Exception: pass

        # Không lưu id(cell._tc): table.cell(...) tạo wrapper tạm, Python có thể
        # tái sử dụng id sau khi object cũ được GC -> cell hoàn toàn khác bị tưởng
        # là "đã fill" và Word xuất hiện ô trống dù JSON OCR có text.
        # Giữ trực tiếp XML element trong set vừa ổn định vừa xử lý đúng merged cell.
        filled_tcs = set()
        for cell_data in sorted(cells, key=lambda c: (int(c.get("row", 0)), int(c.get("col", 0)))):
            r, c = int(cell_data.get("row", 0)), int(cell_data.get("col", 0))
            if 0 <= r < rows and 0 <= c < cols:
                cell = table.cell(r, c)
                tc = cell._tc
                if tc not in filled_tcs:
                    filled_tcs.add(tc)
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
                    self._set_cell_margins(cell, self.cfg.table_cell_margin_mm)
                    value=sanitize_text(cell_data.get("text", "") or "")
                    cell.text=value
                    size=self._fit_text_pt(value,min(self.cfg.body_font_pt,self.cfg.table_font_pt),
                                           cell.width.pt-2*Mm(self.cfg.table_cell_margin_mm).pt-2,min_pt=10.5)
                    for p in cell.paragraphs:
                        self._reset_paragraph(p)
                        p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                        p.paragraph_format.line_spacing = self.cfg.table_line_spacing_multiple
                        for run in p.runs:
                            run.font.name=self.cfg.font_name
                            run.font.size=Pt(size)

    def _infer_grid_edges(self, table_bbox, rows: int, cols: int, cells: list[dict]):
        tx1, ty1, tx2, ty2 = map(float, table_bbox)
        xs = [[] for _ in range(cols + 1)]
        ys = [[] for _ in range(rows + 1)]
        xs[0].append(tx1); xs[-1].append(tx2)
        ys[0].append(ty1); ys[-1].append(ty2)

        for c in cells:
            if not c.get("coordinate"): continue
            x1, y1, x2, y2 = map(float, c["coordinate"])
            r, col = int(c.get("row", 0)), int(c.get("col", 0))
            rs, cs = max(1, int(c.get("rowspan", 1))), max(1, int(c.get("colspan", 1)))
            if 0 <= col <= cols: xs[col].append(x1)
            if 0 <= col + cs <= cols: xs[col + cs].append(x2)
            if 0 <= r <= rows: ys[r].append(y1)
            if 0 <= r + rs <= rows: ys[r + rs].append(y2)

        def resolve(samples, start, end, n):
            edges = [float(median(s)) if s else None for s in samples]
            edges[0], edges[-1] = float(start), float(end)
            # Ignore conflicting or out-of-bounds interior samples. A
            # malformed cell must not push the inferred grid past table bbox.
            minimum=max(.001,(end-start)/max(1,n)*.025)
            prev=float(start)
            for i in range(1,n):
                v=edges[i]
                if v is None or v<=prev+minimum or v>=end-minimum*(n-i):
                    edges[i]=None
                else:
                    prev=v
            known = [i for i, v in enumerate(edges) if v is not None]
            for a, b in zip(known, known[1:]):
                if b - a > 1:
                    step = (edges[b] - edges[a]) / (b - a)
                    for k in range(a + 1, b): edges[k] = edges[a] + step * (k - a)
            fallback = (end - start) / max(1, n)
            for i in range(1, n + 1):
                if edges[i] is None: edges[i] = edges[i - 1] + fallback
                if edges[i] <= edges[i - 1]: edges[i] = edges[i - 1] + minimum
            return edges

        return resolve(xs, tx1, tx2, cols), resolve(ys, ty1, ty2, rows)

    def _setup_default_font(self, doc: Document) -> None:
        style = doc.styles["Normal"]
        style.font.name = self.cfg.font_name
        style.font.size = Pt(self.cfg.body_font_pt)
        rPr = style.element.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None: rPr.insert(0, OxmlElement("w:rFonts"))
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rPr.find(qn("w:rFonts")).set(qn(attr), self.cfg.font_name)

    def _font_size_for_label(self, label: str, height_px=None) -> float:
        sizes = {"doc_title": self.cfg.doc_title_font_pt, "paragraph_title": self.cfg.paragraph_title_font_pt,
                 "figure_title": self.cfg.figure_title_font_pt, "header": self.cfg.header_font_pt,
                 "footer": self.cfg.footer_font_pt, "footnote": self.cfg.footer_font_pt,
                 "number": self.cfg.number_font_pt}
        base=sizes.get(str(label).lower(),self.cfg.body_font_pt)
        reference=self._reference_text_height_px
        if not self.cfg.adaptive_font or reference is None or height_px is None or reference<=0:
            return base
        # Scale conservatively. Text bbox includes ascenders, descenders and
        # crop padding; it is not an exact measure of points.
        ratio=max(.65,min(1.55,float(height_px)/reference))
        estimated=base*(.30+.70*ratio)
        return max(self.cfg.adaptive_font_min_pt,min(self.cfg.adaptive_font_max_pt,estimated))

    def _style_run(self, run, label: str, height_px=None) -> None:
        run.font.name = self.cfg.font_name
        run.font.size = Pt(self._font_size_for_label(label,height_px))
        run.bold = label in self.cfg.bold_labels
        run.italic = label in self.cfg.italic_labels

    def _reset_paragraph(self, p) -> None:
        fmt = p.paragraph_format
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(0)
        fmt.left_indent = Pt(0)
        fmt.right_indent = Pt(0)
        fmt.first_line_indent = Pt(0)
        fmt.keep_with_next = False
        fmt.keep_together = False

    @staticmethod
    def _set_table_layout_fixed(table):
        if table._tbl.tblPr.find(qn("w:tblLayout")) is None: table._tbl.tblPr.append(OxmlElement("w:tblLayout"))
        table._tbl.tblPr.find(qn("w:tblLayout")).set(qn("w:type"), "fixed")

    @staticmethod
    def _set_table_width(table, w):
        if table._tbl.tblPr.find(qn("w:tblW")) is None: table._tbl.tblPr.append(OxmlElement("w:tblW"))
        node = table._tbl.tblPr.find(qn("w:tblW"))
        node.set(qn("w:type"), "dxa"); node.set(qn("w:w"), str(w))

    @staticmethod
    def _set_table_indent(table, w):
        if table._tbl.tblPr.find(qn("w:tblInd")) is None: table._tbl.tblPr.append(OxmlElement("w:tblInd"))
        node = table._tbl.tblPr.find(qn("w:tblInd"))
        node.set(qn("w:type"), "dxa"); node.set(qn("w:w"), str(max(0, w)))

    @staticmethod
    def _set_cell_width(cell, w):
        tcPr = cell._tc.get_or_add_tcPr()
        if tcPr.find(qn("w:tcW")) is None: tcPr.append(OxmlElement("w:tcW"))
        node = tcPr.find(qn("w:tcW"))
        node.set(qn("w:type"), "dxa"); node.set(qn("w:w"), str(w))

    @staticmethod
    def _set_cell_margins(cell, margin_mm):
        tw = int(round(Mm(margin_mm).twips))
        tcPr = cell._tc.get_or_add_tcPr()
        if tcPr.find(qn("w:tcMar")) is None: tcPr.append(OxmlElement("w:tcMar"))
        for side in ("top", "left", "bottom", "right"):
            if tcPr.find(qn("w:tcMar")).find(qn(f"w:{side}")) is None: tcPr.find(qn("w:tcMar")).append(OxmlElement(f"w:{side}"))
            node = tcPr.find(qn("w:tcMar")).find(qn(f"w:{side}"))
            node.set(qn("w:w"), str(max(0, tw))); node.set(qn("w:type"), "dxa")

    @staticmethod
    def _set_table_borders(table, size):
        if table._tbl.tblPr.find(qn("w:tblBorders")) is None: table._tbl.tblPr.append(OxmlElement("w:tblBorders"))
        borders = table._tbl.tblPr.find(qn("w:tblBorders"))
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            if borders.find(qn(f"w:{edge}")) is None: borders.append(OxmlElement(f"w:{edge}"))
            node = borders.find(qn(f"w:{edge}"))
            if size <= 0: node.set(qn("w:val"), "nil")
            else:
                node.set(qn("w:val"), "single"); node.set(qn("w:sz"), str(size)); node.set(qn("w:space"), "0"); node.set(qn("w:color"), "000000")

    def _crop(self, image, bbox):
        x1, y1, x2, y2 = map(int, map(round, bbox))
        x1, x2 = max(0, min(self._img_w, x1)), max(0, min(self._img_w, x2))
        y1, y2 = max(0, min(self._img_h, y1)), max(0, min(self._img_h, y2))
        if x2 <= x1 or y2 <= y1: return None
        crop = image[y1:y2, x1:x2]
        return crop if crop.size else None

    @staticmethod
    def _encode_png(crop, transparent_ink=False):
        if crop is None or crop.size == 0: return None
        if not transparent_ink: return cv2.imencode(".png", crop)[1].tobytes()
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        alpha = np.clip((235.0 - cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)) * 5.0, 0, 255).astype(np.uint8)
        rgba = np.zeros((gray.shape[0], gray.shape[1], 4), dtype=np.uint8)
        rgba[:, :, 3] = alpha
        return cv2.imencode(".png", rgba)[1].tobytes()

    @staticmethod
    def _clear_default_paragraph(doc: Document) -> None:
        if doc.paragraphs and not doc.paragraphs[0].text and not doc.paragraphs[0].runs:
            parent = doc.paragraphs[0]._p.getparent()
            if parent is not None: parent.remove(doc.paragraphs[0]._p)


def build_docx_from_result_json(image_path, json_path, output_path, config=None, layout_debug_path=None):
    import json
    image = cv2.imread(str(image_path))
    if image is None: raise ValueError("Lỗi đọc ảnh đầu vào.")
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    return AbsoluteDocxRebuilder(config).build(image=image, boxes=data.get("boxes", []), output_path=output_path, layout_debug_path=layout_debug_path)