# src/core/label_normalize.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set


@dataclass(frozen=True)
class NormalizedLabel:
    """
    Bộ label nội bộ dùng xuyên suốt pipeline img2word.

    Không phụ thuộc trực tiếp vào tên label của PaddleOCR.
    """

    TITLE: str = "title"
    HEADING: str = "heading"
    TEXT: str = "text"

    FORMULA: str = "formula"
    TABLE: str = "table"
    IMAGE: str = "image"

    CAPTION: str = "caption"

    HEADER: str = "header"
    FOOTER: str = "footer"
    FOOTNOTE: str = "footnote"

    IGNORE: str = "ignore"


LABEL = NormalizedLabel()


class LabelNormalizer:
    """
    Chuẩn hóa label của PP-DocLayout_plus-L thành label nội bộ
    phục vụ pipeline Image/PDF -> Word.

    Mục tiêu:
        Paddle Layout Detection
                ↓
        LabelNormalizer
                ↓
        title
        heading
        text
        formula
        table
        image
        caption
        header
        footer
        footnote
                ↓
        các engine xử lý tương ứng

    Lưu ý:
    - number / formula_number không được đưa thành block Word riêng.
    - seal / chart / flowchart / figure được giữ dưới dạng image.
    - table được xử lý riêng bằng TableStructureAnalyzer.
    """

    # ============================================================
    # LABEL MAPPING
    # ============================================================

    LABEL_MAP: Mapping[str, str] = {

        # --------------------------------------------------------
        # DOCUMENT TITLE
        # --------------------------------------------------------
        "doc_title": LABEL.TITLE,

        # --------------------------------------------------------
        # SECTION / PARAGRAPH TITLE
        # --------------------------------------------------------
        "paragraph_title": LABEL.HEADING,
        "abstract_title": LABEL.HEADING,
        "reference_title": LABEL.HEADING,
        "refer_title": LABEL.HEADING,
        "content_title": LABEL.HEADING,

        # --------------------------------------------------------
        # NORMAL TEXT
        # --------------------------------------------------------
        "text": LABEL.TEXT,
        "abstract": LABEL.TEXT,
        "content": LABEL.TEXT,
        "reference": LABEL.TEXT,
        "aside_text": LABEL.TEXT,
        "algorithm": LABEL.TEXT,

        # --------------------------------------------------------
        # FORMULA
        # --------------------------------------------------------
        "formula": LABEL.FORMULA,

        # --------------------------------------------------------
        # TABLE
        # --------------------------------------------------------
        "table": LABEL.TABLE,

        # --------------------------------------------------------
        # VISUAL OBJECT
        #
        # Không OCR chúng thành paragraph.
        # Crop nguyên vùng rồi đưa vào Word sẽ giữ layout tốt hơn.
        # --------------------------------------------------------
        "image": LABEL.IMAGE,
        "figure": LABEL.IMAGE,
        "chart": LABEL.IMAGE,
        "flowchart": LABEL.IMAGE,
        "seal": LABEL.IMAGE,

        # --------------------------------------------------------
        # CAPTION
        # --------------------------------------------------------
        "table_title": LABEL.CAPTION,
        "chart_title": LABEL.CAPTION,
        "figure_title": LABEL.CAPTION,
        "figure_table_chart_title": LABEL.CAPTION,

        # --------------------------------------------------------
        # HEADER
        # --------------------------------------------------------
        "header": LABEL.HEADER,

        # Nếu header là ảnh thì vẫn coi là header.
        # Engine phía sau có thể dùng original_label để biết
        # phải OCR hay crop ảnh.
        "header_image": LABEL.HEADER,

        # --------------------------------------------------------
        # FOOTER
        # --------------------------------------------------------
        "footer": LABEL.FOOTER,
        "footer_image": LABEL.FOOTER,

        # --------------------------------------------------------
        # FOOTNOTE
        # --------------------------------------------------------
        "footnote": LABEL.FOOTNOTE,

        # --------------------------------------------------------
        # IGNORE
        #
        # Không nên dựng thành paragraph độc lập.
        # Có thể xử lý bằng spatial relation ở bước sau.
        # --------------------------------------------------------
        "number": LABEL.IGNORE,
        "formula_number": LABEL.IGNORE,
    }

    # ============================================================
    # LABEL GROUPS
    # ============================================================

    TEXTUAL_LABELS: Set[str] = {
        LABEL.TITLE,
        LABEL.HEADING,
        LABEL.TEXT,
        LABEL.CAPTION,
        LABEL.HEADER,
        LABEL.FOOTER,
        LABEL.FOOTNOTE,
    }

    VISUAL_LABELS: Set[str] = {
        LABEL.IMAGE,
        LABEL.TABLE,
        LABEL.FORMULA,
    }

    OCR_LABELS: Set[str] = {
        LABEL.TITLE,
        LABEL.HEADING,
        LABEL.TEXT,
        LABEL.CAPTION,
        LABEL.HEADER,
        LABEL.FOOTER,
        LABEL.FOOTNOTE,
    }

    VALID_LABELS: Set[str] = {
        LABEL.TITLE,
        LABEL.HEADING,
        LABEL.TEXT,
        LABEL.FORMULA,
        LABEL.TABLE,
        LABEL.IMAGE,
        LABEL.CAPTION,
        LABEL.HEADER,
        LABEL.FOOTER,
        LABEL.FOOTNOTE,
        LABEL.IGNORE,
    }

    # ============================================================
    # BASIC NORMALIZATION
    # ============================================================

    @classmethod
    def normalize(
        cls,
        label: Optional[str],
        *,
        unknown_label: str = LABEL.IGNORE,
    ) -> str:
        """
        Chuyển label Paddle thành label nội bộ.

        Example:
            doc_title       -> title
            paragraph_title -> heading
            text            -> text
            chart           -> image
        """

        if label is None:
            return unknown_label

        normalized_input = str(label).strip().lower()

        if not normalized_input:
            return unknown_label

        return cls.LABEL_MAP.get(
            normalized_input,
            unknown_label,
        )

    # ============================================================
    # SINGLE BOX
    # ============================================================

    @classmethod
    def normalize_box(
        cls,
        box: Mapping[str, Any],
        *,
        label_key: str = "label",
        normalized_key: str = "normalized_label",
        original_key: str = "original_label",
    ) -> Dict[str, Any]:
        """
        Normalize một layout box.

        Không mutate box gốc.

        Input:
            {
                "label": "paragraph_title",
                "coordinate": [100, 100, 500, 150],
                "score": 0.98
            }

        Output:
            {
                "label": "paragraph_title",
                "coordinate": [...],
                "score": 0.98,
                "original_label": "paragraph_title",
                "normalized_label": "heading"
            }
        """

        result = dict(box)

        original_label = result.get(label_key)

        result[original_key] = original_label

        result[normalized_key] = cls.normalize(
            original_label
        )

        return result

    # ============================================================
    # MULTIPLE BOXES
    # ============================================================

    @classmethod
    def normalize_boxes(
        cls,
        boxes: Iterable[Mapping[str, Any]],
        *,
        label_key: str = "label",
        normalized_key: str = "normalized_label",
        original_key: str = "original_label",
        remove_ignored: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Normalize toàn bộ danh sách layout boxes.
        """

        results: List[Dict[str, Any]] = []

        for box in boxes:

            normalized_box = cls.normalize_box(
                box,
                label_key=label_key,
                normalized_key=normalized_key,
                original_key=original_key,
            )

            if (
                remove_ignored
                and normalized_box.get(normalized_key)
                == LABEL.IGNORE
            ):
                continue

            results.append(normalized_box)

        return results

    # ============================================================
    # LABEL CHECK HELPERS
    # ============================================================

    @classmethod
    def is_textual(cls, label: Optional[str]) -> bool:
        """
        Label có phải loại cần OCR bằng VietOCR không.
        """

        return cls.normalize(label) in cls.TEXTUAL_LABELS

    @classmethod
    def requires_ocr(cls, label: Optional[str]) -> bool:
        """
        Có cần đưa vào text OCR engine không.
        """

        return cls.normalize(label) in cls.OCR_LABELS

    @classmethod
    def is_table(cls, label: Optional[str]) -> bool:
        return cls.normalize(label) == LABEL.TABLE

    @classmethod
    def is_formula(cls, label: Optional[str]) -> bool:
        return cls.normalize(label) == LABEL.FORMULA

    @classmethod
    def is_image(cls, label: Optional[str]) -> bool:
        return cls.normalize(label) == LABEL.IMAGE

    @classmethod
    def is_ignored(cls, label: Optional[str]) -> bool:
        return cls.normalize(label) == LABEL.IGNORE

    # ============================================================
    # ROUTING
    # ============================================================

    @classmethod
    def get_processor(cls, label: Optional[str]) -> str:
        """
        Trả về processor tương ứng.

        Hữu ích cho pipeline dispatch.

        Returns:
            "text"
            "formula"
            "table"
            "image"
            "ignore"
        """

        normalized = cls.normalize(label)

        if normalized in cls.OCR_LABELS:
            return "text"

        if normalized == LABEL.FORMULA:
            return "formula"

        if normalized == LABEL.TABLE:
            return "table"

        if normalized == LABEL.IMAGE:
            return "image"

        return "ignore"

    # ============================================================
    # DEBUG
    # ============================================================

    @classmethod
    def get_unknown_labels(
        cls,
        boxes: Iterable[Mapping[str, Any]],
        *,
        label_key: str = "label",
    ) -> Set[str]:
        """
        Tìm label mà PP-DocLayout trả về nhưng LABEL_MAP chưa khai báo.

        Rất hữu ích khi Paddle update model hoặc phát sinh label mới.
        """

        unknown: Set[str] = set()

        for box in boxes:

            raw_label = box.get(label_key)

            if raw_label is None:
                continue

            label = str(raw_label).strip().lower()

            if label and label not in cls.LABEL_MAP:
                unknown.add(label)

        return unknown