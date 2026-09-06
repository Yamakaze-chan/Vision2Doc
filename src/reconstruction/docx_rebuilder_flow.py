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
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, Twips

# Import từ layout_builder cục bộ của hệ thống
from src.reconstruction.layout_builder import (
    CoordinateLayoutBuilder,
    DocumentLayout,
    LayoutConfig,
    LayoutItem,
    InlineBlock,
)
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
    body_font_pt: float = 12.0
    paragraph_title_font_pt: float = 12.5
    doc_title_font_pt: float = 14.0
    figure_title_font_pt: float = 11.0
    header_font_pt: float = 11.0
    footer_font_pt: float = 10.0
    number_font_pt: float = 11.0
    formula_text_font_pt: float = 12.0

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

    # V6: body = đúng một paragraph cho mỗi OCR line.
    # Không frame, không text box, không absolute-position object.
    strict_line_flow: bool = True

    # =========================================================
    # TABLE
    # =========================================================
    table_cell_margin_mm: float = 1.5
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

        # Log backend Equation một lần khi dựng Word. Nếu latex2mathml hoặc
        # MML2OMML.XSL chưa có, project vẫn chạy bằng fallback parser nội bộ.
        if self.cfg.formula_mode == "omml":
            status = formula_backend_status()
            if status["preferred_backend_ready"]:
                print(
                    "[WORD FORMULA] LaTeX -> MathML -> OMML (Microsoft Word XSLT)"
                )
                print(f"[WORD FORMULA] XSLT: {status['mml2omml_xsl']}")
            else:
                missing = []
                if not status["latex2mathml"]:
                    missing.append("latex2mathml")
                if not status["mml2omml_xsl"]:
                    missing.append("MML2OMML.XSL")
                print(
                    "[WORD FORMULA] Native OMML fallback parser "
                    f"(preferred backend missing: {', '.join(missing)})"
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

        doc = Document()

        self._setup_page(doc)
        self._setup_default_font(doc)
        self._clear_default_paragraph(doc)

        items = list(layout.items)
        consumed_ids: set[int] = set()

        if self.cfg.enable_header_two_column:
            header_items = self._collect_header_items(items)
            if header_items is not None:
                left_items, right_items = header_items
                self._render_two_column_header(doc, image, left_items, right_items)
                for item in left_items + right_items:
                    consumed_ids.add(id(item))

        footer_group = None
        footer_ids: set[int] = set()
        if self.cfg.enable_footer_two_column:
            footer_group = self._collect_footer_items(
                [item for item in items if id(item) not in consumed_ids]
            )
            if footer_group is not None:
                left_footer, right_footer = footer_group
                footer_ids = {id(item) for item in left_footer + right_footer}

        footer_rendered = False

        for item in items:
            if id(item) in consumed_ids:
                continue

            if id(item) in footer_ids:
                if not footer_rendered and footer_group is not None:
                    self._render_two_column_footer(
                        doc, image, footer_group[0], footer_group[1]
                    )
                    footer_rendered = True
                continue

            if item.kind == "line" and item.line is not None:
                self._render_line(doc, image, item)
            elif item.kind == "table":
                self._render_table(doc, image, item)
            elif item.kind == "image":
                self._render_image_block(doc, image, item)

        doc.save(str(output_path))
        return output_path

    def _setup_page(self, doc: Document) -> None:
        section = doc.sections[0]
        section.page_width = Mm(self.cfg.page_width_mm)
        section.page_height = Mm(self.cfg.page_height_mm)
        section.left_margin = Mm(self.cfg.margin_left_mm)
        section.right_margin = Mm(self.cfg.margin_right_mm)
        section.top_margin = Mm(self.cfg.margin_top_mm)
        section.bottom_margin = Mm(self.cfg.margin_bottom_mm)

        content_w_tw = section.page_width.twips - section.left_margin.twips - section.right_margin.twips
        content_h_tw = section.page_height.twips - section.top_margin.twips - section.bottom_margin.twips

        sx = content_w_tw / max(1, self._img_w)
        sy = content_h_tw / max(1, self._img_h)

        if self.cfg.fit_keep_aspect:
            scale = min(sx, sy)
            self._sx = scale
            self._sy = scale
            self._ox = max(0.0, (content_w_tw - self._img_w * scale) / 2.0)
            self._oy = max(0.0, (content_h_tw - self._img_h * scale) / 2.0)
        else:
            self._sx = sx
            self._sy = sy
            self._ox = 0.0
            self._oy = 0.0

    def _x_tw(self, x_px: float) -> int:
        return int(round(self._ox + float(x_px) * self._sx))

    def _dx_tw(self, px: float) -> int:
        return max(0, int(round(float(px) * self._sx)))

    def _dy_tw(self, px: float) -> int:
        return max(0, int(round(float(px) * self._sy)))

    def _collect_header_items(self, items: list[LayoutItem]):
        top_limit = self._img_h * self.cfg.header_region_ratio
        split_x = self._img_w * self.cfg.header_split_ratio

        candidates = [i for i in items if i.kind == "line" and i.line and i.bbox[1] <= top_limit]
        if len(candidates) < 2: return None

        left_items, right_items = [], []
        for item in candidates:
            if (item.bbox[0] + item.bbox[2]) / 2.0 < split_x:
                left_items.append(item)
            else:
                right_items.append(item)

        if len(left_items) < self.cfg.header_min_items_each_side or len(right_items) < self.cfg.header_min_items_each_side:
            return None

        left_items.sort(key=lambda i: (i.bbox[1], i.bbox[0]))
        right_items.sort(key=lambda i: (i.bbox[1], i.bbox[0]))
        return left_items, right_items

    def _render_two_column_header(self, doc: Document, image: np.ndarray, left_items: list[LayoutItem], right_items: list[LayoutItem]) -> None:
        table = doc.add_table(rows=1, cols=2)
        table.autofit = False
        self._set_table_layout_fixed(table)
        self._set_table_borders(table, 0)

        total_tw = self._dx_tw(self._img_w)
        left_tw = int(total_tw * 0.48)
        self._set_cell_width(table.cell(0, 0), left_tw)
        self._set_cell_width(table.cell(0, 1), max(1, total_tw - left_tw))
        self._set_cell_margins(table.cell(0, 0), 0.0)
        self._set_cell_margins(table.cell(0, 1), 0.0)

        for cell, side_items, align in ((table.cell(0, 0), left_items, WD_ALIGN_PARAGRAPH.CENTER), (table.cell(0, 1), right_items, WD_ALIGN_PARAGRAPH.CENTER)):
            cell.text = ""
            for idx, item in enumerate(side_items):
                p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
                self._reset_paragraph(p)
                p.alignment = align
                self._render_blocks_into_paragraph(p, image, item.line.blocks, line_x1=item.bbox[0], ignore_horizontal_position=True)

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

        Fix quan trọng:
        Ở đề thi, phần cuối Câu 5 nằm dưới ~82% chiều cao trang.
        V4 hiểu nhầm các dòng này + "--Hết--" là footer 2 cột,
        khiến Word đẩy nửa câu sang trái/phải.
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

    def _collect_footer_items(self, items: list[LayoutItem]):
        """
        V5:
        Không dùng tọa độ Y đơn thuần để quyết định footer 2 cột.

        Body dài (đề thi, bài tập, hợp đồng...) hoàn toàn có thể đi xuống
        80-90% chiều cao ảnh. Nếu chỉ xét Y, nội dung body sẽ bị đưa vào
        borderless table và "nhảy loạn" trong Word.
        """

        bottom_limit = self._img_h * self.cfg.footer_region_ratio
        split_x = self._img_w * self.cfg.footer_split_ratio

        candidates = [
            item
            for item in items
            if item.kind in {"line", "image"}
            and item.bbox[1] >= bottom_limit
        ]

        if len(candidates) < 2:
            return None

        left_items = []
        right_items = []

        for item in candidates:
            center_x = (
                item.bbox[0] + item.bbox[2]
            ) / 2.0

            if center_x < split_x:
                left_items.append(item)
            else:
                right_items.append(item)

        if (
            len(left_items) < self.cfg.footer_min_items_each_side
            or len(right_items) < self.cfg.footer_min_items_each_side
        ):
            return None

        left_items.sort(
            key=lambda item: (
                item.bbox[1],
                item.bbox[0],
            )
        )
        right_items.sort(
            key=lambda item: (
                item.bbox[1],
                item.bbox[0],
            )
        )

        # Chỉ thật sự dựng 2 cột khi có ngữ cảnh footer/chữ ký.
        if not self._footer_has_signature_context(
            left_items,
            right_items,
        ):
            return None

        return left_items, right_items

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

        total_tw = self._dx_tw(self._img_w)
        left_tw = int(total_tw * 0.48)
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
                )
            elif item.kind == "image":
                self._append_crop_image(
                    p,
                    image,
                    item.bbox,
                    transparent_ink=False,
                    max_width_tw=max_image_width_tw,
                )

    def _render_line(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        if not item.line or not item.line.blocks: return

        p = doc.add_paragraph()
        self._reset_paragraph(p)

        # 1. ÉP THẲNG HÀNG (SNAP GRID)
        raw_x1 = min(block.bbox[0] for block in item.line.blocks)
        snapped_x1 = self._get_snapped_x(raw_x1)
        p.paragraph_format.left_indent = Twips(self._x_tw(snapped_x1))

        # 2. XỬ LÝ DÃN DÒNG & KHOẢNG CÁCH THÔNG MINH
        if self.cfg.use_smart_spacing:
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
            p.paragraph_format.line_spacing = self.cfg.paragraph_line_spacing_multiple
            
            # Ước tính chiều cao trung bình của dòng
            line_h = max(1.0, item.bbox[3] - item.bbox[1])
            
            # Nếu khoảng trống phía trước lớn hơn 60% chiều cao dòng -> coi là đoạn mới
            if item.gap_before_px > line_h * 0.6:
                p.paragraph_format.space_before = Pt(self.cfg.paragraph_space_before_pt)
            else:
                p.paragraph_format.space_before = Pt(0)
        else:
            # Code cũ (nếu muốn giữ nguyên theo pixel tuyệt đối)
            gap_pt = self._dy_pt(item.gap_before_px) * 0.52
            p.paragraph_format.space_before = Pt(min(36.0, max(0.0, gap_pt)))
            p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            p.paragraph_format.line_spacing = Pt(13.0)

        self._render_blocks_into_paragraph(p, image, item.line.blocks, line_x1=raw_x1, ignore_horizontal_position=False)

    def _render_blocks_into_paragraph(self, p, image: np.ndarray, blocks: list[InlineBlock], line_x1: float, ignore_horizontal_position: bool) -> None:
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
            previous_x2 = x2

    def _append_formula(self, paragraph, image: np.ndarray, block: InlineBlock) -> None:
        latex = sanitize_text(block.latex or "").strip()
        if not latex:
            return

        if self.cfg.formula_mode == "omml":
            try:
                omml = latex_to_omml(latex)
                if omml is not None:
                    # m:oMath được append trực tiếp vào paragraph => inline math,
                    # không tạo frame/textbox và không tạo paragraph riêng.
                    paragraph._p.append(omml)
                    return
            except Exception:
                pass

        # Fallback compact, không in nguyên chuỗi LaTeX dài vì sẽ làm Word wrap
        # sai dòng so với ảnh gốc.
        linear = latex_to_linear_text(latex) or latex
        run = paragraph.add_run(f" {linear} ")
        self._style_run(run, "formula")

    def _render_image_block(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        p = doc.add_paragraph()
        self._reset_paragraph(p)
        p.paragraph_format.space_before = Pt(6.0)
        
        snapped_x = self._get_snapped_x(item.bbox[0])
        p.paragraph_format.left_indent = Twips(self._x_tw(snapped_x))
        self._append_crop_image(p, image, item.bbox, transparent_ink=False)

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

        width_tw = self._dx_tw(
            max(
                1.0,
                float(bbox[2]) - float(bbox[0]),
            )
        )
        height_tw = self._dy_tw(
            max(
                1.0,
                float(bbox[3]) - float(bbox[1]),
            )
        )

        if (
            max_width_tw is not None
            and width_tw > max_width_tw
        ):
            ratio = (
                float(max_width_tw)
                / max(1.0, float(width_tw))
            )

            width_tw = int(
                round(width_tw * ratio)
            )
            height_tw = int(
                round(height_tw * ratio)
            )

        run = paragraph.add_run()
        run.add_picture(
            BytesIO(data),
            width=Twips(max(1, width_tw)),
            height=Twips(max(1, height_tw)),
        )
        return True

    def _render_table(self, doc: Document, image: np.ndarray, item: LayoutItem) -> None:
        structure = (item.source or {}).get("table") or {}
        rows, cols = int(structure.get("rows") or 0), int(structure.get("cols") or 0)
        if rows <= 0 or cols <= 0:
            self._render_image_block(doc, image, item)
            return

        doc.add_paragraph() # Cách bảng ra một chút
        table = doc.add_table(rows=rows, cols=cols)
        table.autofit = False
        self._set_table_layout_fixed(table)

        tx1, ty1, tx2, ty2 = map(float, item.bbox)
        # Bảng cũng nên bắt thẳng hàng lề trái
        snapped_tx1 = self._get_snapped_x(tx1)
        self._set_table_indent(table, self._x_tw(snapped_tx1))
        self._set_table_width(table, self._dx_tw(tx2 - tx1))

        self._set_table_borders(table, 0 if "borderless" in str(structure.get("mode") or "").lower() else self.cfg.bordered_table_line_size_eighth_pt)

        cells = structure.get("cells") or []
        x_edges, y_edges = self._infer_grid_edges(item.bbox, rows, cols, cells)

        for c in range(cols):
            self._set_cell_width(table.cell(0, c), self._dx_tw(x_edges[c + 1] - x_edges[c]))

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
                    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                    self._set_cell_margins(cell, self.cfg.table_cell_margin_mm)
                    cell.text = sanitize_text(cell_data.get("text", ""))
                    if cell.paragraphs:
                        cell.paragraphs[0].paragraph_format.line_spacing_rule = WD_LINE_SPACING.MULTIPLE
                        cell.paragraphs[0].paragraph_format.line_spacing = 1.15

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
            known = [i for i, v in enumerate(edges) if v is not None]
            for a, b in zip(known, known[1:]):
                if b - a > 1:
                    step = (edges[b] - edges[a]) / (b - a)
                    for k in range(a + 1, b): edges[k] = edges[a] + step * (k - a)
            fallback = (end - start) / max(1, n)
            for i in range(1, n + 1):
                if edges[i] is None: edges[i] = edges[i - 1] + fallback
                if edges[i] <= edges[i - 1]: edges[i] = edges[i - 1] + 1.0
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

    def _font_size_for_label(self, label: str) -> float:
        sizes = {"doc_title": self.cfg.doc_title_font_pt, "paragraph_title": self.cfg.paragraph_title_font_pt, "figure_title": self.cfg.figure_title_font_pt}
        return sizes.get(str(label).lower(), self.cfg.body_font_pt)

    def _style_run(self, run, label: str) -> None:
        run.font.name = self.cfg.font_name
        run.font.size = Pt(self._font_size_for_label(label))
        run.bold = label in self.cfg.bold_labels
        run.italic = label in self.cfg.italic_labels

    def _reset_paragraph(self, p) -> None:
        fmt = p.paragraph_format
        fmt.space_before = Pt(0)
        fmt.space_after = Pt(0)
        fmt.left_indent = Pt(0)
        fmt.right_indent = Pt(0)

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