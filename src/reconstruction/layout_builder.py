from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional
from src.core.pipeline_safety import write_debug_json
from src.core.layout_cleanup import effective_label


BBox = list[float]


LABEL_PRIORITY = {
    "doc_title": 100,
    "paragraph_title": 90,
    "figure_title": 82,
    "vision_title": 80,
    "header": 72,
    "footer": 72,
    "footnote": 72,
    "number": 68,
    "formula_number": 68,
    "text": 50,
    "aside_text": 45,
    "formula": 40,
}


@dataclass
class LayoutConfig:
    min_vertical_overlap_ratio: float = 0.45
    max_center_distance_ratio: float = 0.55
    max_height_ratio_for_same_line: float = 2.2
    visual_labels: tuple[str, ...] = (
        "image", "chart", "flowchart", "figure", "vision",
    )

    # V3: lớp bảo vệ cuối cho block overlap trước khi dựng Word.
    deduplicate_inline_blocks: bool = True
    inline_duplicate_iou: float = 0.42
    inline_duplicate_vertical_overlap: float = 0.74
    inline_duplicate_horizontal_overlap: float = 0.68

    # V4: không gom hai cột xa nhau thành cùng một Word line.
    separate_columns: bool = True
    max_cross_source_gap_ratio: float = 0.06
    max_cross_source_center_distance_ratio: float = 0.28
    max_cross_source_horizontal_overlap_ratio: float = 0.25

    # V4: visual từ full + tile chỉ giữ một bản.
    deduplicate_visual_items: bool = True

    # V6: một bbox line đã qua TextLineSplitter là một dòng vật lý.
    # Không flatten segment rồi group lại toàn cục, vì formula cao/thấp có thể
    # bị ghép nhầm sang dòng kế bên.
    preserve_source_lines: bool = True
    visual_duplicate_iou: float = 0.50
    visual_duplicate_coverage: float = 0.90


@dataclass
class InlineBlock:
    kind: str
    bbox: BBox
    label: str = ""
    text: str = ""
    latex: str = ""
    source: dict[str, Any] = field(default_factory=dict)

    @property
    def x1(self): return self.bbox[0]
    @property
    def y1(self): return self.bbox[1]
    @property
    def x2(self): return self.bbox[2]
    @property
    def y2(self): return self.bbox[3]
    @property
    def width(self): return max(1.0, self.x2 - self.x1)
    @property
    def height(self): return max(1.0, self.y2 - self.y1)
    @property
    def center_y(self): return (self.y1 + self.y2) / 2.0


@dataclass
class LayoutLine:
    bbox: BBox
    blocks: list[InlineBlock] = field(default_factory=list)

    @property
    def x1(self): return self.bbox[0]

    @property
    def center_y(self): return (self.bbox[1] + self.bbox[3]) / 2.0


@dataclass
class LayoutItem:
    kind: str
    bbox: BBox
    line: Optional[LayoutLine] = None
    source: Optional[dict[str, Any]] = None
    gap_before_px: float = 0.0


@dataclass
class DocumentLayout:
    width_px: int
    height_px: int
    items: list[LayoutItem] = field(default_factory=list)
    visual_ownership: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        result = []
        for item in self.items:
            row = {
                "kind": item.kind,
                "bbox": item.bbox,
                "gap_before_px": item.gap_before_px,
            }
            if item.kind == "line" and item.line is not None:
                row["blocks"] = [
                    {
                        "kind": b.kind,
                        "bbox": b.bbox,
                        "label": b.label,
                        "text": b.text,
                        "latex": b.latex,
                        "region_id": b.source.get("region_id"),
                    }
                    for b in item.line.blocks
                ]
            result.append(row)

        return {
            "width_px": self.width_px,
            "height_px": self.height_px,
            "items": result,
            "visual_ownership": self.visual_ownership,
        }

    def save_debug_json(self, path: str) -> None:
        write_debug_json(path, self.to_dict())


class CoordinateLayoutBuilder:
    """
    Suy luận document flow từ coordinate.

    V3 thêm một lớp dedup ở InlineBlock level.
    Đây là lớp cuối trước Word nên nếu multi-scale còn sót duplicate,
    Word vẫn không bị ghi hai lần cùng một vùng.
    """

    def __init__(self, config: Optional[LayoutConfig] = None):
        self.cfg = config or LayoutConfig()
        self._image_width = 1.0
        self._image_height = 1.0

    def build(
        self,
        boxes: list[dict[str, Any]],
        image_width: int,
        image_height: int,
    ) -> DocumentLayout:
        self._image_width = max(1.0, float(image_width))
        self._image_height = max(1.0, float(image_height))

        valid_boxes = [
            b for b in boxes
            if self._valid_bbox(b.get("coordinate"))
        ]

        valid_boxes, visual_ownership = self._resolve_overlapping_captions(valid_boxes)
        table_boxes = [b for b in valid_boxes if b.get("table")]
        table_regions = [self._bbox(b) for b in table_boxes]

        items: list[LayoutItem] = []
        loose_blocks: list[InlineBlock] = []
        source_lines: list[LayoutLine] = []
        visual_items: list[LayoutItem] = []

        for box in valid_boxes:
            bbox = self._bbox(box)

            if box.get("table"):
                items.append(LayoutItem("table", bbox, source=box))
                continue

            if self._inside_any_table(bbox, table_regions):
                continue

            if self._is_standalone_visual(box):
                visual_items.append(LayoutItem("image", bbox, source=box))
                continue

            blocks = self._box_to_inline_blocks(box)
            if not blocks:
                continue

            # V6: line từ TextLineSplitter / mixed OCR đã có thứ tự đúng.
            # Giữ toàn bộ TEXT + FORMULA của source này trong một LayoutLine.
            # Đây là paragraph thường của Word, KHÔNG dùng frame.
            if (
                self.cfg.preserve_source_lines
                and box.get("sub_label")
                and box.get("segments")
            ):
                blocks.sort(key=lambda b: b.x1)
                source_lines.append(
                    LayoutLine(
                        bbox=list(bbox),
                        blocks=blocks,
                    )
                )
            else:
                loose_blocks.extend(blocks)

        if self.cfg.deduplicate_inline_blocks:
            loose_blocks = self._deduplicate_inline_blocks(loose_blocks)

        if self.cfg.deduplicate_visual_items:
            visual_items = self._deduplicate_visual_items(visual_items)
        items.extend(visual_items)

        lines = list(source_lines)
        lines.extend(self._group_into_lines(loose_blocks))

        # V7: if PP-DocLayout splits one physical body line into two adjacent
        # source blocks, join the fragments before line-level de-duplication.
        # This is intentionally conservative and never bridges wide columns.
        lines = self._merge_adjacent_source_lines(lines)
        lines = self._deduplicate_layout_lines(lines)

        for line in lines:
            items.append(LayoutItem("line", line.bbox, line=line))

        items.sort(key=self._document_sort_key)

        previous_bottom: Optional[float] = None
        for item in items:
            if previous_bottom is None:
                item.gap_before_px = max(0.0, item.bbox[1])
            else:
                item.gap_before_px = max(0.0, item.bbox[1] - previous_bottom)

            previous_bottom = max(
                item.bbox[3],
                previous_bottom if previous_bottom is not None else item.bbox[3],
            )

        return DocumentLayout(image_width, image_height, items, visual_ownership)

    def _resolve_overlapping_captions(self, boxes):
        """A partly overlapping, picture-owned caption must not appear twice.

        Only claim caption-like labels already substantially inside a visual.
        Extend the crop to the full caption instead of cropping away the
        signature or rendering its visible name twice. Separate captions stay
        editable. Do not mutate detector/OCR data in result_split.json.
        """
        boxes = [dict(b) for b in boxes]
        visuals = [b for b in boxes if self._is_standalone_visual(b)]
        removed = set()
        decisions=[]
        for b in boxes:
            if self._label(b) not in {"figure_title","vision_title"} or not b.get("text"):
                continue
            a=self._bbox(b)
            aw=max(1.,a[2]-a[0]);ah=max(1.,a[3]-a[1])
            for v in visuals:
                q=self._bbox(v)
                inter_x=max(0.,min(a[2],q[2])-max(a[0],q[0]))
                inter_y=max(0.,min(a[3],q[3])-max(a[1],q[1]))
                if (inter_x/aw>=.93 and inter_y/ah>=.55
                    and a[1]>=q[1]+.60*(q[3]-q[1])
                    and a[3]<=q[3]+.65*ah):
                    old=list(q)
                    v["coordinate"]=[min(a[0],q[0]),min(a[1],q[1]),max(a[2],q[2]),max(a[3],q[3])]
                    removed.add(id(b))
                    decisions.append({"reason":"caption_already_in_visual","caption_bbox":a,
                                      "old_visual_bbox":old,"new_visual_bbox":v["coordinate"],
                                      "text":b["text"]})
                    break
        return [b for b in boxes if id(b) not in removed],decisions

    def _box_to_inline_blocks(self, box: dict[str, Any]) -> list[InlineBlock]:
        bbox = self._bbox(box)
        label = self._label(box)
        segments = box.get("segments") or []

        if segments:
            result = []
            for seg in segments:
                sb = seg.get("coordinate") or bbox
                if not self._valid_bbox(sb):
                    continue

                stype = str(seg.get("type") or "text").lower()

                if stype == "formula":
                    latex = str(seg.get("latex") or "").strip()
                    if latex:
                        result.append(
                            InlineBlock(
                                kind="formula",
                                bbox=self._normalize_bbox(sb),
                                label="formula",
                                latex=latex,
                                source=box,
                            )
                        )
                else:
                    text = str(seg.get("text") or "").strip()
                    if text:
                        result.append(
                            InlineBlock(
                                kind="text",
                                bbox=self._normalize_bbox(sb),
                                label=label or "text",
                                text=text,
                                source=box,
                            )
                        )

            if result:
                return result

        if box.get("latex") is not None or label == "formula":
            latex = str(box.get("latex") or "").strip()
            if not latex:
                return []
            return [
                InlineBlock(
                    kind="formula",
                    bbox=bbox,
                    label="formula",
                    latex=latex,
                    source=box,
                )
            ]

        text = str(box.get("text") or "").strip()
        if text:
            return [
                InlineBlock(
                    kind="text",
                    bbox=bbox,
                    label=label or "text",
                    text=text,
                    source=box,
                )
            ]

        return []

    def _deduplicate_inline_blocks(
        self,
        blocks: list[InlineBlock],
    ) -> list[InlineBlock]:
        """
        Loại duplicate cuối cùng bằng geometry.

        Text-vs-formula KHÔNG dedup vì đây có thể là mixed line hợp lệ.
        Text-vs-text có overlap lớn -> giữ semantic label mạnh hơn.
        """
        ordered = sorted(
            blocks,
            key=lambda b: (
                LABEL_PRIORITY.get(b.label, 0),
                1 if b.kind == "text" else 0,
                b.width * b.height,
            ),
            reverse=True,
        )

        kept: list[InlineBlock] = []

        for candidate in ordered:
            duplicate = False

            for existing in kept:
                if candidate.kind != existing.kind:
                    continue

                if candidate.kind == "text":
                    if self._inline_same_region(candidate, existing):
                        duplicate = True
                        break

                elif candidate.kind == "formula":
                    if self._inline_formula_same_region(candidate, existing):
                        duplicate = True
                        break

            if not duplicate:
                kept.append(candidate)

        kept.sort(key=lambda b: (b.center_y, b.x1))
        return kept

    def _inline_same_region(
        self,
        a: InlineBlock,
        b: InlineBlock,
    ) -> bool:
        iou = self._bbox_iou(a.bbox, b.bbox)
        v = self._vertical_overlap_min(a.bbox, b.bbox)
        h = self._horizontal_overlap_min(a.bbox, b.bbox)
        area_ratio = max(
            a.width * a.height,
            b.width * b.height,
        ) / max(
            1.0,
            min(a.width * a.height, b.width * b.height),
        )
        center_dist = abs(a.center_y - b.center_y) / max(a.height, b.height)

        if iou >= self.cfg.inline_duplicate_iou:
            return True

        return (
            v >= self.cfg.inline_duplicate_vertical_overlap
            and h >= self.cfg.inline_duplicate_horizontal_overlap
            and area_ratio <= 2.6
            and center_dist <= 0.38
        )

    def _inline_formula_same_region(
        self,
        a: InlineBlock,
        b: InlineBlock,
    ) -> bool:
        iou = self._bbox_iou(a.bbox, b.bbox)
        coverage = self._bbox_min_coverage(a.bbox, b.bbox)
        return iou >= 0.42 or coverage >= 0.90

    def _deduplicate_visual_items(
        self,
        items: list[LayoutItem],
    ) -> list[LayoutItem]:
        """
        Full-page visual được ưu tiên hơn tile visual nếu hai bbox gần như cùng vùng.
        Điều này xử lý đúng trường hợp con dấu/chữ ký bị chèn 2 lần.
        """
        def quality(item: LayoutItem):
            source = item.source or {}
            detect_source = str(source.get("detect_source") or "")
            full_bonus = 1 if detect_source.startswith("full") else 0
            score = float(source.get("score") or 0.0)
            area = self._bbox_area(item.bbox)
            return (full_bonus, score, -area)

        ordered = sorted(items, key=quality, reverse=True)
        kept: list[LayoutItem] = []

        for candidate in ordered:
            duplicate = False
            for existing in kept:
                iou = self._bbox_iou(candidate.bbox, existing.bbox)
                coverage = self._bbox_min_coverage(candidate.bbox, existing.bbox)
                if (
                    iou >= self.cfg.visual_duplicate_iou
                    or coverage >= self.cfg.visual_duplicate_coverage
                ):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(candidate)

        kept.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return kept

    @staticmethod
    def _same_source_line(line: LayoutLine, block: InlineBlock) -> bool:
        return any(existing.source is block.source for existing in line.blocks)

    def _looks_like_separate_columns(
        self,
        line: LayoutLine,
        block: InlineBlock,
    ) -> bool:
        """
        Chỉ áp dụng cho block đến từ HAI source khác nhau.

        Segment text + formula của cùng OCR line dùng cùng source nên không bị tách.
        """
        if not self.cfg.separate_columns:
            return False
        if self._same_source_line(line, block):
            return False

        a = line.bbox
        b = block.bbox
        ah = max(1.0, a[3] - a[1])
        bh = max(1.0, b[3] - b[1])
        max_h = max(ah, bh)

        if b[0] >= a[2]:
            gap = b[0] - a[2]
        elif a[0] >= b[2]:
            gap = a[0] - b[2]
        else:
            gap = 0.0

        if gap >= max(
            2.5 * max_h,
            self._image_width * self.cfg.max_cross_source_gap_ratio,
        ):
            return True

        acx = (a[0] + a[2]) / 2.0
        bcx = (b[0] + b[2]) / 2.0
        center_dx = abs(acx - bcx)
        h_overlap = self._horizontal_overlap_min(a, b)

        if (
            center_dx >= self._image_width * self.cfg.max_cross_source_center_distance_ratio
            and h_overlap <= self.cfg.max_cross_source_horizontal_overlap_ratio
        ):
            return True

        return False

    def _merge_adjacent_source_lines(self, lines: list[LayoutLine]) -> list[LayoutLine]:
        """Merge complementary fragments of the same physical row.

        ``preserve_source_lines`` prevents accidental global regrouping, but a
        detector can still return the left and right halves of one sentence as
        two source boxes. Merge only when the fragments are horizontally close,
        strongly aligned in Y, and clearly not two distant columns.
        """
        if len(lines) <= 1:
            return lines

        ordered = sorted(lines, key=lambda line: (line.center_y, line.x1))
        merged: list[LayoutLine] = []

        for candidate in ordered:
            best_idx = None
            best_gap = float("inf")

            for i, existing in enumerate(merged):
                a, b = existing.bbox, candidate.bbox
                a_ids={blk.source.get("region_id") for blk in existing.blocks if blk.source.get("region_id") is not None}
                b_ids={blk.source.get("region_id") for blk in candidate.blocks if blk.source.get("region_id") is not None}
                same_region = bool(a_ids & b_ids)
                if same_region:
                    # V25: two physical fragments from one parent can be a
                    # split word row. Require a nearby spanning row as independent
                    # geometry evidence; don't merge repeated column gutters.
                    from src.core.structural_safety import merge_same_region_fragments
                    peers=[list(q.bbox) for q in ordered if any(
                        blk.source.get("region_id") in (a_ids & b_ids) for blk in q.blocks)]
                    _, repairs=merge_same_region_fragments(peers)
                    if not any({tuple(a),tuple(b)}=={tuple(x) for x in e["inputs"]} for e in repairs):
                        continue
                ah = max(1.0, a[3] - a[1])
                bh = max(1.0, b[3] - b[1])
                max_h = max(ah, bh)
                min_h = min(ah, bh)
                if max_h / min_h > 1.8:
                    continue

                v = self._vertical_overlap_min(a, b)
                center_dy = abs(existing.center_y - candidate.center_y) / max_h
                if v < 0.62 and center_dy > 0.28:
                    continue

                # Only merge non-overlapping complements. Overlapping rows are
                # handled by de-duplication instead of concatenating OCR twice.
                if candidate.bbox[0] >= existing.bbox[2]:
                    gap = candidate.bbox[0] - existing.bbox[2]
                elif existing.bbox[0] >= candidate.bbox[2]:
                    gap = existing.bbox[0] - candidate.bbox[2]
                else:
                    continue

                max_gap = max(2.2 * max_h, self._image_width * 0.018)
                if gap > max_gap:
                    continue

                # Explicit wide-column guard.
                acx = (a[0] + a[2]) / 2.0
                bcx = (b[0] + b[2]) / 2.0
                if abs(acx - bcx) > self._image_width * 0.30 and gap > max_h:
                    continue

                if gap < best_gap:
                    best_gap = gap
                    best_idx = i

            if best_idx is None:
                merged.append(candidate)
                continue

            target = merged[best_idx]
            target.blocks.extend(candidate.blocks)
            target.blocks.sort(key=lambda block: block.x1)
            target.bbox = self._union_bbox([block.bbox for block in target.blocks])

        merged.sort(key=lambda line: (line.center_y, line.x1))
        return merged

    def _deduplicate_layout_lines(
        self,
        lines: list[LayoutLine],
    ) -> list[LayoutLine]:
        """
        Dedup ở cấp DÒNG, không ở cấp segment.

        Nếu full/tile cùng sinh một line gần như trùng nhau, giữ line có
        semantic label mạnh hơn và score source cao hơn. Không trộn block của
        hai line với nhau.
        """
        def quality(line: LayoutLine):
            priorities = [LABEL_PRIORITY.get(b.label, 0) for b in line.blocks]
            scores = [float((b.source or {}).get("score") or 0.0) for b in line.blocks]
            full = any(
                str((b.source or {}).get("detect_source") or "").startswith("full")
                for b in line.blocks
            )
            return (max(priorities or [0]), max(scores or [0.0]), 1 if full else 0)

        ordered = sorted(lines, key=quality, reverse=True)
        kept: list[LayoutLine] = []

        for candidate in ordered:
            duplicate = False
            for existing in kept:
                iou = self._bbox_iou(candidate.bbox, existing.bbox)
                v = self._vertical_overlap_min(candidate.bbox, existing.bbox)
                h = self._horizontal_overlap_min(candidate.bbox, existing.bbox)

                if iou >= 0.58 or (v >= 0.86 and h >= 0.86):
                    duplicate = True
                    break

            if not duplicate:
                kept.append(candidate)

        kept.sort(key=lambda line: (line.center_y, line.x1))
        return kept

    def _group_into_lines(self, blocks: list[InlineBlock]) -> list[LayoutLine]:
        candidates = sorted(blocks, key=lambda b: (b.center_y, b.x1))
        lines: list[LayoutLine] = []

        for block in candidates:
            best_index = None
            best_score = -1.0

            for i, line in enumerate(lines):
                score = self._same_line_score(line, block)
                if score > best_score:
                    best_score = score
                    best_index = i

            if best_index is not None and best_score >= 0:
                line = lines[best_index]
                line.blocks.append(block)
                line.blocks.sort(key=lambda b: b.x1)
                line.bbox = self._union_bbox([b.bbox for b in line.blocks])
            else:
                lines.append(LayoutLine(list(block.bbox), [block]))

        for line in lines:
            line.blocks.sort(key=lambda b: b.x1)
            line.bbox = self._union_bbox([b.bbox for b in line.blocks])

        lines.sort(key=lambda line: (line.center_y, line.x1))
        return lines

    def _same_line_score(self, line: LayoutLine, block: InlineBlock) -> float:
        if self._looks_like_separate_columns(line, block):
            return -1.0

        a = line.bbox
        b = block.bbox

        ah = max(1.0, a[3] - a[1])
        bh = max(1.0, b[3] - b[1])

        height_ratio = max(ah, bh) / max(1.0, min(ah, bh))
        if height_ratio > self.cfg.max_height_ratio_for_same_line:
            return -1.0

        overlap = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        overlap_ratio = overlap / max(1.0, min(ah, bh))

        ac = (a[1] + a[3]) / 2.0
        bc = (b[1] + b[3]) / 2.0
        center_distance = abs(ac - bc)

        allowed = max(ah, bh) * self.cfg.max_center_distance_ratio

        if overlap_ratio >= self.cfg.min_vertical_overlap_ratio:
            return 2.0 + overlap_ratio

        if center_distance <= allowed:
            return 1.0 - center_distance / max(1.0, allowed)

        return -1.0

    def _is_standalone_visual(self, box: dict[str, Any]) -> bool:
        label = self._label(box)
        original = str(box.get("label") or "").lower()

        is_visual = (
            label in self.cfg.visual_labels
            or original in self.cfg.visual_labels
        )
        if not is_visual:
            return False

        has_content = bool(
            str(box.get("text") or "").strip()
            or box.get("segments")
            or box.get("latex") is not None
        )
        return not has_content

    @staticmethod
    def _document_sort_key(item: LayoutItem):
        y = (
            item.line.center_y
            if item.kind == "line" and item.line is not None
            else item.bbox[1]
        )
        return (y, item.bbox[0], item.bbox[3])

    @staticmethod
    def _inside_any_table(bbox: BBox, table_regions: list[BBox]) -> bool:
        if not table_regions:
            return False

        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        for tx1, ty1, tx2, ty2 in table_regions:
            if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
                return True

        return False

    @staticmethod
    def _label(box: dict[str, Any]) -> str:
        return effective_label(box)

    @classmethod
    def _bbox(cls, box: dict[str, Any]) -> BBox:
        return cls._normalize_bbox(box["coordinate"])

    @staticmethod
    def _normalize_bbox(bbox: Iterable[float]) -> BBox:
        x1, y1, x2, y2 = map(float, list(bbox)[:4])
        return [x1, y1, x2, y2]

    @staticmethod
    def _valid_bbox(bbox: Any) -> bool:
        if not bbox:
            return False
        try:
            if len(bbox) < 4:
                return False
            x1, y1, x2, y2 = map(float, bbox[:4])
            return x2 > x1 and y2 > y1
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _union_bbox(bboxes: list[BBox]) -> BBox:
        return [
            min(b[0] for b in bboxes),
            min(b[1] for b in bboxes),
            max(b[2] for b in bboxes),
            max(b[3] for b in bboxes),
        ]

    @staticmethod
    def _bbox_iou(a: BBox, b: BBox) -> float:
        inter = CoordinateLayoutBuilder._bbox_intersection(a, b)
        if inter <= 0:
            return 0.0
        aa = CoordinateLayoutBuilder._bbox_area(a)
        ba = CoordinateLayoutBuilder._bbox_area(b)
        return inter / max(1.0, aa + ba - inter)

    @staticmethod
    def _bbox_min_coverage(a: BBox, b: BBox) -> float:
        inter = CoordinateLayoutBuilder._bbox_intersection(a, b)
        if inter <= 0:
            return 0.0
        aa = CoordinateLayoutBuilder._bbox_area(a)
        ba = CoordinateLayoutBuilder._bbox_area(b)
        return inter / max(1.0, min(aa, ba))

    @staticmethod
    def _bbox_intersection(a: BBox, b: BBox) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        if x2 <= x1 or y2 <= y1:
            return 0.0
        return (x2 - x1) * (y2 - y1)

    @staticmethod
    def _bbox_area(a: BBox) -> float:
        return max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])

    @staticmethod
    def _vertical_overlap_min(a: BBox, b: BBox) -> float:
        inter = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        ah = max(1.0, a[3] - a[1])
        bh = max(1.0, b[3] - b[1])
        return inter / min(ah, bh)

    @staticmethod
    def _horizontal_overlap_min(a: BBox, b: BBox) -> float:
        inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        aw = max(1.0, a[2] - a[0])
        bw = max(1.0, b[2] - b[0])
        return inter / min(aw, bw)
