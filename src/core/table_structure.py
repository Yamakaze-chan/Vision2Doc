from dataclasses import dataclass
import cv2
import numpy as np


@dataclass
class TableCell:
    row: int
    col: int
    bbox: tuple
    rowspan: int = 1
    colspan: int = 1


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        if self.p[x] != x:
            self.p[x] = self.find(self.p[x])
        return self.p[x]

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


# =========================================================
# BORDERED TABLE
# =========================================================

class BorderedTableAnalyzer:
    def __init__(self, sep=0.5, padding=3):
        self.sep = sep
        self.padding = padding

    @staticmethod
    def _cluster(values, gap=5):
        if values is None or len(values) == 0:
            return []

        values = sorted(map(int, values))
        groups = [[values[0]]]

        for v in values[1:]:
            if v - groups[-1][-1] <= gap:
                groups[-1].append(v)
            else:
                groups.append([v])

        return [int(np.median(g)) for g in groups]

    @staticmethod
    def _binary(img):
        gray = (
            cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if img.ndim == 3 else img
        )

        return cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31, 15
        )

    def _masks(self, binary):
        h, w = binary.shape

        hk = cv2.getStructuringElement(
            cv2.MORPH_RECT, (max(15, w // 35), 1)
        )
        vk = cv2.getStructuringElement(
            cv2.MORPH_RECT, (1, max(15, h // 35))
        )

        hm = cv2.morphologyEx(binary, cv2.MORPH_OPEN, hk)
        vm = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vk)

        # Chỉ giữ line dài + mảnh + có giao điểm
        hm = self._filter_lines(hm, vm, horizontal=True)
        vm = self._filter_lines(vm, hm, horizontal=False)

        return hm, vm


    @staticmethod
    def _count_runs(arr):
        idx = np.flatnonzero(arr)

        if len(idx) == 0:
            return 0

        return 1 + np.sum(np.diff(idx) > 3)


    def _filter_lines(self, mask, other, horizontal):
        H, W = mask.shape
        out = np.zeros_like(mask)

        other = cv2.dilate(
            other,
            np.ones((3, 3), np.uint8)
        )

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)

        for i in range(1, n):
            x, y, w, h, _ = stats[i]

            length = w if horizontal else h
            thick = h if horizontal else w

            min_len = (
                W * 0.12
                if horizontal
                else H * 0.12
            )

            # Loại i, 1, 0, dấu -, =
            if length < min_len:
                continue

            if length / max(thick, 1) < 6:
                continue

            component = labels[y:y+h, x:x+w] == i
            other_roi = other[y:y+h, x:x+w] > 0

            cross = component & other_roi

            # Đường bảng phải giao ít nhất 2 line vuông góc
            if horizontal:
                crossings = self._count_runs(
                    cross.any(axis=0)
                )
            else:
                crossings = self._count_runs(
                    cross.any(axis=1)
                )

            if crossings < 2:
                continue

            out[labels == i] = 255

        return out


    def _grid(self, hm, vm, repair=False):
        if repair:
            hm = cv2.morphologyEx(
                hm,
                cv2.MORPH_CLOSE,
                np.ones((1, 7), np.uint8)
            )

            vm = cv2.morphologyEx(
                vm,
                cv2.MORPH_CLOSE,
                np.ones((7, 1), np.uint8)
            )

        ys = self._component_coords(
            hm,
            horizontal=True
        )

        xs = self._component_coords(
            vm,
            horizontal=False
        )

        return xs, ys


    def _component_coords(self, mask, horizontal):
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask)

        coords = []

        for i in range(1, n):
            x, y, w, h, _ = stats[i]

            coords.append(
                y + h // 2
                if horizontal
                else x + w // 2
            )

        return self._cluster(coords, gap=5)

    @staticmethod
    def _score(mask, coord, a, b, horizontal):
        h, w = mask.shape
        p = 2

        if horizontal:
            roi = mask[
                max(0, coord-p):min(h, coord+p+1),
                max(0, a):min(w, b)
            ]
            return (
                float((roi > 0).any(axis=0).mean())
                if roi.size else 0
            )

        roi = mask[
            max(0, a):min(h, b),
            max(0, coord-p):min(w, coord+p+1)
        ]

        return (
            float((roi > 0).any(axis=1).mean())
            if roi.size else 0
        )

    def _cell(self, r, c, rs, cs, xs, ys):
        p = self.padding

        return TableCell(
            row=r,
            col=c,
            rowspan=rs,
            colspan=cs,
            bbox=(
                xs[c] + p,
                ys[r] + p,
                xs[c + cs] - p,
                ys[r + rs] - p
            )
        )

    def analyze(self, img, repair=False):
        binary = self._binary(img)
        hm, vm = self._masks(binary)

        # Repair chỉ dùng để tìm grid.
        # Việc xác định merge vẫn dùng mask gốc.
        xs, ys = self._grid(hm, vm, repair)

        if len(xs) < 2 or len(ys) < 2:
            return None

        rows = len(ys) - 1
        cols = len(xs) - 1

        dsu = DSU(rows * cols)
        idx = lambda r, c: r * cols + c

        # colspan: thiếu vertical separator
        for r in range(rows):
            for c in range(cols - 1):
                if self._score(
                    vm, xs[c + 1],
                    ys[r] + 2,
                    ys[r + 1] - 2,
                    False
                ) < self.sep:
                    dsu.union(
                        idx(r, c),
                        idx(r, c + 1)
                    )

        # rowspan: thiếu horizontal separator
        for r in range(rows - 1):
            for c in range(cols):
                if self._score(
                    hm, ys[r + 1],
                    xs[c] + 2,
                    xs[c + 1] - 2,
                    True
                ) < self.sep:
                    dsu.union(
                        idx(r, c),
                        idx(r + 1, c)
                    )

        groups = {}

        for r in range(rows):
            for c in range(cols):
                groups.setdefault(
                    dsu.find(idx(r, c)), []
                ).append((r, c))

        cells = []

        for slots in groups.values():
            rs = [r for r, _ in slots]
            cs = [c for _, c in slots]

            r1, r2 = min(rs), max(rs)
            c1, c2 = min(cs), max(cs)

            rowspan = r2 - r1 + 1
            colspan = c2 - c1 + 1

            # Merge lỗi thành hình chữ L -> trả atomic cells
            if len(slots) != rowspan * colspan:
                for r, c in slots:
                    cells.append(
                        self._cell(
                            r, c, 1, 1, xs, ys
                        )
                    )
                continue

            cells.append(
                self._cell(
                    r1, c1,
                    rowspan, colspan,
                    xs, ys
                )
            )

        cells.sort(key=lambda x: (x.row, x.col))

        return {
            "rows": rows,
            "cols": cols,
            "cells": cells,
            "x_lines": xs,
            "y_lines": ys,
            "binary": binary,
            "horizontal_mask": hm,
            "vertical_mask": vm
        }


# =========================================================
# BORDERLESS TABLE
# =========================================================

class BorderlessTableAnalyzer:
    def __init__(self, padding=2):
        self.padding = padding

    @staticmethod
    def _cluster(values, threshold):
        if values is None or len(values) == 0:
            return []

        values = sorted(map(float, values))
        groups = [[values[0]]]

        for v in values[1:]:
            if v - np.mean(groups[-1]) <= threshold:
                groups[-1].append(v)
            else:
                groups.append([v])

        return [
            float(np.mean(g))
            for g in groups
        ]

    @staticmethod
    def _bounds(centers, size):
        centers = sorted(centers)

        if not centers:
            return [0, size]

        return (
            [0]
            + [
                int((a + b) / 2)
                for a, b in zip(
                    centers[:-1],
                    centers[1:]
                )
            ]
            + [size]
        )

    def analyze(self, img, text_boxes):
        if text_boxes is None or len(text_boxes) == 0:
            return None

        h, w = img.shape[:2]
        boxes = np.asarray(text_boxes, dtype=int)

        x = boxes[:, 0]  # left alignment
        y = (boxes[:, 1] + boxes[:, 3]) / 2

        heights = boxes[:, 3] - boxes[:, 1]
        median_h = max(
            5,
            float(np.median(heights))
        )

        row_centers = self._cluster(
            y, median_h * 0.7
        )

        col_centers = self._cluster(
            x, median_h * 1.5
        )

        if not row_centers or not col_centers:
            return None

        rb = self._bounds(row_centers, h)
        cb = self._bounds(col_centers, w)

        rows = len(row_centers)
        cols = len(col_centers)

        occupied = {}

        # text box -> cell
        for box, bx, by in zip(boxes, x, y):
            r = int(np.argmin(
                np.abs(
                    np.asarray(row_centers) - by
                )
            ))

            c = int(np.argmin(
                np.abs(
                    np.asarray(col_centers) - bx
                )
            ))

            occupied.setdefault(
                (r, c), []
            ).append(
                tuple(map(int, box))
            )

        # Full grid kể cả empty cell
        cells = []
        p = self.padding

        for r in range(rows):
            for c in range(cols):
                cells.append(
                    TableCell(
                        row=r,
                        col=c,
                        bbox=(
                            cb[c] + p,
                            rb[r] + p,
                            cb[c + 1] - p,
                            rb[r + 1] - p
                        )
                    )
                )

        return {
            "rows": rows,
            "cols": cols,
            "cells": cells,
            "text_boxes": occupied,
            "row_centers": row_centers,
            "col_centers": col_centers
        }


# =========================================================
# MAIN
# =========================================================

class TableStructureAnalyzer:
    def __init__(self):
        self.bordered = BorderedTableAnalyzer()
        self.borderless = BorderlessTableAnalyzer()

    def analyze(self, image, text_boxes=None):
        # 1. Normal bordered
        result = self.bordered.analyze(image)

        if result:
            result.update(
                mode="bordered",
                span_reliable=True
            )
            return result

        # 2. Weak / broken bordered
        result = self.bordered.analyze(
            image,
            repair=True
        )

        if result:
            result.update(
                mode="weak_bordered",
                span_reliable=True
            )
            return result

        # 3. Borderless
        result = self.borderless.analyze(
            image,
            text_boxes
        )

        if result:
            result.update(
                mode="borderless",
                span_reliable=False
            )
            return result

        raise ValueError(
            "Không xác định được cấu trúc bảng."
        )

    @staticmethod
    def crop_cells(image, result):
        h, w = image.shape[:2]
        crops = []

        for cell in result["cells"]:
            x1, y1, x2, y2 = cell.bbox

            x1 = max(0, min(w, x1))
            x2 = max(0, min(w, x2))
            y1 = max(0, min(h, y1))
            y2 = max(0, min(h, y2))

            if x2 > x1 and y2 > y1:
                crops.append(
                    (
                        cell,
                        image[y1:y2, x1:x2].copy()
                    )
                )

        return crops

    @staticmethod
    def draw_debug(image, result):
        out = image.copy()

        for cell in result["cells"]:
            x1, y1, x2, y2 = cell.bbox

            cv2.rectangle(
                out,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

            cv2.putText(
                out,
                f"{cell.row},{cell.col} "
                f"{cell.rowspan}x{cell.colspan}",
                (x1 + 3, y1 + 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 0, 0),
                1
            )

        return out