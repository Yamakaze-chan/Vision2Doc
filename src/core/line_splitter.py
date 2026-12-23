import cv2
import numpy as np


class TextLineSplitter:
    PATCH_VERSION = "V13"
    def __init__(
        self,
        max_skew_angle: float = 3.0,
        skew_step: float = 0.5,
        valley_ratio: float = 0.30,
        min_line_height_ratio: float = 0.01,
        padding_y: int = 2,
        gap_threshold_ratio: float = 0.12,
        min_segment_ink_ratio: float = 0.025,
        local_deskew: bool = False,
    ):
        self.max_skew_angle = max_skew_angle
        self.skew_step = skew_step
        self.valley_ratio = valley_ratio
        self.min_line_height_ratio = min_line_height_ratio
        self.padding_y = padding_y
        self.gap_threshold_ratio = gap_threshold_ratio
        self.min_segment_ink_ratio = min_segment_ink_ratio
        # The page-level DocumentPreprocessor already handles deskew. Doing a
        # second per-block rotation makes wide OCR line boxes overlap heavily.
        # Keep it opt-in for legacy experiments only.
        self.local_deskew = bool(local_deskew)

    # =========================================================
    # PREPROCESS
    # =========================================================

    def _remove_shadow(self, gray: np.ndarray) -> np.ndarray:
        h, w = gray.shape
        sigma = max(5, int(min(h, w) * 0.15))
        background = cv2.GaussianBlur(gray, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return cv2.divide(gray, background, scale=255)

    def _binarize(self, gray: np.ndarray) -> np.ndarray:
        normalized = self._remove_shadow(gray)
        _, binary = cv2.threshold(
            normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
        return cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1
        )

    # =========================================================
    # DESKEW
    # =========================================================

    def _projection_score(self, binary: np.ndarray) -> float:
        return float(np.var(np.sum(binary > 0, axis=1)))

    def _deskew_crop(self, gray: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        h, w = gray.shape
        center = (w / 2.0, h / 2.0)
        binary = self._binarize(gray)

        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        if not self.local_deskew or self.max_skew_angle <= 0:
            return binary, 0.0, identity

        best_angle, best_score, best_binary = 0.0, -1.0, binary
        angles = np.arange(
            -self.max_skew_angle,
            self.max_skew_angle + self.skew_step,
            self.skew_step,
        )

        for angle in angles:
            if abs(angle) < 0.01:
                rotated = binary
            else:
                matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(
                    binary,
                    matrix,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )

            score = self._projection_score(rotated)
            if score > best_score:
                best_score, best_angle, best_binary = score, float(angle), rotated

        inverse_matrix = (
            cv2.getRotationMatrix2D(center, -best_angle, 1.0)
            if abs(best_angle) > 0.01
            else np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        )

        return best_binary, best_angle, inverse_matrix

    # =========================================================
    # PROJECTION
    # =========================================================

    def _smooth_projection(self, projection: np.ndarray) -> np.ndarray:
        projection = projection.astype(np.float32)
        kernel_size = max(3, int(len(projection) * 0.05))
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = min(kernel_size, 11)
        return cv2.GaussianBlur(
            projection.reshape(-1, 1), (1, kernel_size), 0
        ).flatten()

    def _active_bounds(self, projection: np.ndarray):
        if len(projection) == 0:
            return None
        max_value = float(np.max(projection))
        if max_value <= 0:
            return None
        active_rows = np.where(projection > max_value * 0.05)[0]
        if len(active_rows) == 0:
            return None
        return int(active_rows[0]), int(active_rows[-1]), max_value

    # =========================================================
    # STRONG GAPS + WEAK VALLEYS
    # =========================================================

    def _find_gap_split_points(self, projection: np.ndarray) -> list[int]:
        """
        Tìm các khoảng trắng thật sự giữa hai dòng.

        Đây là phần sửa chính cho các trường hợp:
        - một bbox chứa hai dòng vật lý liền nhau;
        - cell bảng có 3-4 dòng nhưng valley cũ không tìm được;
        - tránh tách một sliver/noise rất mỏng thành dòng OCR giả.
        """
        h = len(projection)
        if h < 10:
            return []

        smoothed = self._smooth_projection(projection)
        bounds = self._active_bounds(smoothed)
        if bounds is None:
            return []
        top, bottom, max_value = bounds

        low = smoothed <= max_value * self.gap_threshold_ratio
        runs = []
        start = None
        for y in range(top + 1, bottom):
            if low[y] and start is None:
                start = y
            elif not low[y] and start is not None:
                runs.append((start, y - 1))
                start = None
        if start is not None:
            runs.append((start, bottom - 1))

        search_radius = max(10, int(round(h * 0.18)))
        points = []
        for a, b in runs:
            if b - a + 1 < 2:
                continue

            left = smoothed[max(top, a - search_radius):a]
            right = smoothed[b + 1:min(bottom + 1, b + 1 + search_radius)]
            if left.size == 0 or right.size == 0:
                continue

            left_peak = float(np.max(left))
            right_peak = float(np.max(right))
            if left_peak < max_value * 0.22 or right_peak < max_value * 0.22:
                continue

            points.append(int(round((a + b) / 2.0)))

        return points

    def _find_valley_split_points(self, projection: np.ndarray) -> list[int]:
        """Valley detector cũ, giữ làm fallback cho các dòng rất sát nhau."""
        h = len(projection)
        if h < 10:
            return []

        projection = self._smooth_projection(projection)
        bounds = self._active_bounds(projection)
        if bounds is None:
            return []
        top, bottom, max_value = bounds

        min_line_height = max(
            6, int((bottom - top + 1) * self.min_line_height_ratio)
        )

        candidates = []
        for y in range(top + min_line_height, bottom - min_line_height + 1):
            current = projection[y]
            if current <= projection[y - 1] and current <= projection[y + 1]:
                left_peak = np.max(
                    projection[max(top, y - min_line_height):y]
                )
                right_peak = np.max(
                    projection[y + 1:min(bottom + 1, y + min_line_height + 1)]
                )

                if left_peak > 0 and right_peak > 0:
                    valley_depth = current / min(left_peak, right_peak)
                    if valley_depth <= self.valley_ratio:
                        candidates.append((y, valley_depth))

        if not candidates:
            return []

        groups = [[candidates[0]]]
        for candidate in candidates[1:]:
            if candidate[0] - groups[-1][-1][0] <= 3:
                groups[-1].append(candidate)
            else:
                groups.append([candidate])

        return [min(group, key=lambda item: item[1])[0] for group in groups]

    @staticmethod
    def _cluster_points(points: list[int], height: int) -> list[int]:
        if not points:
            return []
        points = sorted(set(map(int, points)))
        cluster_gap = max(3, int(round(height * 0.07)))

        groups = [[points[0]]]
        for p in points[1:]:
            if p - groups[-1][-1] <= cluster_gap:
                groups[-1].append(p)
            else:
                groups.append([p])

        return [int(round(float(np.mean(g)))) for g in groups]

    def _prune_artifact_splits(
        self,
        projection: np.ndarray,
        points: list[int],
    ) -> list[int]:
        """
        Loại split tạo ra một sliver/noise ở đầu/cuối block.

        Ví dụ ảnh hành chính trước đây sinh dòng "antitualizing" cao ~12 px;
        lượng ink của sliver này chỉ ~2% toàn block nên không được xem là dòng.
        """
        if not points:
            return []

        pts = sorted(set(p for p in points if 0 < p < len(projection)))
        total_ink = float(np.sum(projection))
        if total_ink <= 0:
            return []

        changed = True
        while changed and pts:
            changed = False
            bounds = [0, *pts, len(projection)]
            inks = [
                float(np.sum(projection[a:b]))
                for a, b in zip(bounds[:-1], bounds[1:])
            ]
            heights = [b - a for a, b in zip(bounds[:-1], bounds[1:])]

            if (
                inks[0] / total_ink < self.min_segment_ink_ratio
                or heights[0] < 4
            ):
                pts.pop(0)
                changed = True
                continue

            if (
                inks[-1] / total_ink < self.min_segment_ink_ratio
                or heights[-1] < 4
            ):
                pts.pop(-1)
                changed = True
                continue

        return pts


    def _find_ink_band_split_points(self, binary: np.ndarray) -> list[int]:
        """Detect real text-row gaps from binary ink bands.

        Unlike weak projection valleys, this only proposes a split when there is
        an actual low-ink/blank band between two substantial rows. This makes the
        splitter much less likely to cut through Vietnamese diacritics, fraction
        remnants, or camera noise.
        """
        if binary is None or binary.size == 0:
            return []

        h, w = binary.shape[:2]
        if h < 10 or w < 12:
            return []

        projection = np.sum(binary > 0, axis=1).astype(np.float32)
        # A row is active if it contains a small but meaningful amount of ink.
        row_threshold = max(2.0, w * 0.0025)
        active = projection >= row_threshold

        # Close tiny vertical holes so accents/dots remain attached to the body
        # line instead of becoming their own pseudo-row.
        active_u8 = (active.astype(np.uint8) * 255).reshape(-1, 1)
        close_k = max(3, min(7, int(round(h * 0.035))))
        if close_k % 2 == 0:
            close_k += 1
        active_u8 = cv2.morphologyEx(
            active_u8,
            cv2.MORPH_CLOSE,
            np.ones((close_k, 1), np.uint8),
            iterations=1,
        )
        active = active_u8[:, 0] > 0

        bands = []
        start = None
        for y, on in enumerate(active):
            if on and start is None:
                start = y
            elif not on and start is not None:
                bands.append([start, y])
                start = None
        if start is not None:
            bands.append([start, h])

        # Ignore extremely small ink bands. They are usually dust, punctuation
        # fragments, or the top/bottom edge of a glyph.
        substantial = []
        min_band_ink = max(8.0, float(np.sum(binary > 0)) * 0.010)
        for y1, y2 in bands:
            if y2 - y1 < 3:
                continue
            ink = float(np.sum(binary[y1:y2] > 0))
            if ink >= min_band_ink:
                substantial.append([y1, y2])

        if len(substantial) < 2:
            return []

        heights = [b[1] - b[0] for b in substantial]
        median_h = max(4.0, float(np.median(heights)))
        points = []
        for a, b in zip(substantial[:-1], substantial[1:]):
            gap = b[0] - a[1]
            # Require a visible gap, not merely a one-pixel projection dip.
            if gap >= max(2, int(round(median_h * 0.10))):
                points.append(int(round((a[1] + b[0]) / 2.0)))
        return points

    def _find_component_split_points(self, binary: np.ndarray) -> list[int]:
        """Find physical rows using connected ink bands as a projection fallback.

        Projection valleys can disappear when a layout block contains two lines
        connected by accents, braces or camera noise. A light horizontal/vertical
        dilation groups glyphs belonging to the same row, then gaps between row
        bands provide additional split candidates.
        """
        if binary is None or binary.size == 0:
            return []

        h, w = binary.shape[:2]
        if h < 10 or w < 10:
            return []

        ink = (binary > 0).astype(np.uint8) * 255
        kx = max(5, min(41, int(round(w * 0.018))))
        ky = 3 if h >= 24 else 2
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))
        joined = cv2.dilate(ink, kernel, iterations=1)

        n, _, stats, _ = cv2.connectedComponentsWithStats(joined, 8)
        bands = []
        min_width = max(10, int(round(w * 0.035)))
        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            if ch < 3 or cw < min_width or area < 12:
                continue
            bands.append([int(y), int(y + ch)])

        if len(bands) < 2:
            return []

        bands.sort(key=lambda b: (b[0], b[1]))
        merged = [bands[0]]
        for y1, y2 in bands[1:]:
            prev = merged[-1]
            # Same physical row: y-ranges overlap or are separated only by an
            # accent-sized gap.
            if y1 <= prev[1] + 2:
                prev[1] = max(prev[1], y2)
            else:
                merged.append([y1, y2])

        if len(merged) < 2:
            return []

        points = []
        for a, b in zip(merged[:-1], merged[1:]):
            gap_start, gap_end = a[1], b[0]
            if gap_end - gap_start >= 2:
                points.append(int(round((gap_start + gap_end) / 2.0)))
        return points

    def _find_split_points(self, projection: np.ndarray, binary: np.ndarray | None = None) -> list[int]:
        """V8: split only on physically supported row gaps.

        The previous V7 combined strong gaps + component gaps + every weak
        valley. On photographed pages that was still too eager and could cut a
        single printed row into two OCR crops. V8 treats weak valleys only as a
        last-resort candidate and keeps them only when the local projection is
        almost blank.
        """
        h = len(projection)
        if h < 10:
            return []

        strong = self._find_gap_split_points(projection)
        ink_band = self._find_ink_band_split_points(binary) if binary is not None else []
        component = self._find_component_split_points(binary) if binary is not None else []

        primary = self._cluster_points([*strong, *ink_band, *component], h)

        # Weak valleys are accepted only if the valley itself is close to blank.
        # This keeps recall for tightly spaced rows without re-introducing the
        # common cut-through-glyph failure.
        if not primary:
            smoothed = self._smooth_projection(projection)
            max_value = float(np.max(smoothed)) if len(smoothed) else 0.0
            weak = []
            if max_value > 0:
                for p in self._find_valley_split_points(projection):
                    lo = max(0, p - 1)
                    hi = min(len(smoothed), p + 2)
                    local = float(np.mean(smoothed[lo:hi])) if hi > lo else max_value
                    if local <= max_value * 0.16:
                        weak.append(p)
            primary = self._cluster_points(weak, h)

        points = self._prune_artifact_splits(projection, primary)
        if not points:
            return []

        min_distance = max(6, int(round(h * 0.06)))
        filtered = []
        last = 0
        for p in points:
            if p - last >= min_distance:
                filtered.append(p)
                last = p

        if filtered and h - filtered[-1] < min_distance:
            filtered.pop()

        return filtered

    # =========================================================
    # MAP LINE TO ORIGINAL IMAGE
    # =========================================================

    def _map_line_box_by_ink(
        self,
        original_binary: np.ndarray,
        start_y: int,
        end_y: int,
        width: int,
        height: int,
        inverse_matrix: np.ndarray,
        offset_x: int,
        offset_y: int,
        angle: float,
    ) -> list[int]:
        """Map one deskewed row back using component ownership, not a strip AABB.

        A wide photographed line can be slanted enough that *any* full-width
        axis-aligned rectangle overlaps the neighbouring row. V8 warped a whole
        horizontal strip back and therefore still captured ink from adjacent
        lines. V9 assigns each connected glyph/component to exactly one deskewed
        row by transforming its centroid, then derives Y from those owned
        components. This keeps OCR line crops non-overlapping while preserving
        the original page coordinates for DOCX reconstruction.
        """
        start_y = max(0, int(start_y))
        end_y = min(height, int(end_y))
        if end_y <= start_y:
            return [offset_x, offset_y + start_y, offset_x + width, offset_y + end_y]

        # inverse_matrix maps deskewed -> original; invert it to map original
        # component centroids into the deskewed coordinate system.
        try:
            forward = cv2.invertAffineTransform(inverse_matrix)
        except Exception:
            forward = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        n, _, stats, centroids = cv2.connectedComponentsWithStats(
            (original_binary > 0).astype(np.uint8), 8
        )
        owned = []
        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            if area < 2 or cw < 1 or ch < 2:
                continue

            cx, cy = centroids[i]
            pt = np.array([[[float(cx), float(cy)]]], dtype=np.float32)
            mapped = cv2.transform(pt, forward).reshape(-1, 2)[0]
            dy = float(mapped[1])
            if start_y <= dy < end_y:
                owned.append((int(x), int(y), int(cw), int(ch), int(area)))

        if owned:
            # Robustly ignore isolated dust far above/below the main glyph band.
            ys1 = np.array([y for _, y, _, _, _ in owned], dtype=np.float32)
            ys2 = np.array([y + ch for _, y, _, ch, _ in owned], dtype=np.float32)
            areas = np.array([area for *_, area in owned], dtype=np.float32)
            if len(owned) >= 4:
                median_top = float(np.median(ys1))
                median_bottom = float(np.median(ys2))
                ref_h = max(3.0, median_bottom - median_top)
                filtered = [
                    comp for comp in owned
                    if comp[4] >= 3
                    and comp[1] <= median_bottom + ref_h * 1.2
                    and comp[1] + comp[3] >= median_top - ref_h * 1.2
                ]
                if filtered:
                    owned = filtered

            y1 = min(y for _, y, _, _, _ in owned)
            y2 = max(y + ch for _, y, _, ch, _ in owned)
            # Keep the parent X extent so inline formula routing still has the
            # expected horizontal context. Y is the only dimension that causes
            # cross-line contamination.
            pad = max(0, int(self.padding_y))
            # IMPORTANT: the ownership interval [start_y, end_y) is exclusive
            # to this physical row. Never let padding cross that interval,
            # otherwise the same glyph/diacritic can appear in two adjacent
            # VietOCR crops and the Transformer decoder starts inventing words.
            local_y1 = max(start_y, y1 - pad)
            local_y2 = min(end_y, y2 + pad)
            if local_y2 - local_y1 < 4:
                local_y1, local_y2 = start_y, end_y
            return [
                offset_x,
                offset_y + max(0, local_y1),
                offset_x + width,
                offset_y + min(height, local_y2),
            ]

        # Fallback: map the row centre at the block centre. Avoid full-width
        # corner mapping because it inflates Y for non-zero rotation angles.
        cx = width / 2.0
        pts = np.array([[[cx, start_y]], [[cx, end_y]]], dtype=np.float32)
        mapped = cv2.transform(pts, inverse_matrix).reshape(-1, 2)
        y1 = int(np.floor(np.min(mapped[:, 1])))
        y2 = int(np.ceil(np.max(mapped[:, 1])))
        return [
            offset_x,
            offset_y + max(0, y1),
            offset_x + width,
            offset_y + min(height, y2),
        ]

    # =========================================================
    # POST-FILTER FALSE LINE FRAGMENTS
    # =========================================================

    def _line_fragment_stats(self, image: np.ndarray, box: list) -> dict:
        """
        Thống kê một line crop để phát hiện trường hợp splitter cắt xuyên giữa
        thân chữ/diacritics rồi tạo ra một "dòng giả" rất mỏng.

        Dấu hiệu điển hình:
        - line giả có lượng ink thấp hơn rất nhiều line bên cạnh;
        - biên trên/dưới của crop đi xuyên qua nét chữ nên edge ink rất cao.
        """
        x1, y1, x2, y2 = map(int, box)
        h, w = image.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return {"height": 0, "ink": 0.0, "top_edge": 0.0, "bottom_edge": 0.0}

        crop = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        binary = self._binarize(gray) > 0

        if binary.size == 0:
            return {"height": y2 - y1, "ink": 0.0, "top_edge": 0.0, "bottom_edge": 0.0}

        projection = np.sum(binary, axis=1).astype(np.float32)
        max_row = float(np.max(projection)) if projection.size else 0.0
        if max_row <= 0:
            return {"height": y2 - y1, "ink": 0.0, "top_edge": 0.0, "bottom_edge": 0.0}

        edge_rows = max(1, min(3, len(projection) // 4))
        top_edge = float(np.mean(projection[:edge_rows]) / max_row)
        bottom_edge = float(np.mean(projection[-edge_rows:]) / max_row)

        return {
            "height": y2 - y1,
            "ink": float(np.sum(binary)),
            "top_edge": top_edge,
            "bottom_edge": bottom_edge,
        }

    def _filter_false_line_fragments(self, image: np.ndarray, line_boxes: list[list[int]]) -> list[list[int]]:
        """
        Repair projection splits that cut THROUGH one physical text line.

        Older versions simply dropped a suspicious thin fragment. That avoided
        hallucinated OCR, but it could also throw away Vietnamese diacritics or
        the top/bottom half of real glyphs. V5 merges edge-cut fragments back
        into the most plausible neighbour; only isolated low-ink slivers are
        discarded.
        """
        if len(line_boxes) <= 1:
            return line_boxes

        boxes = [list(map(int, b)) for b in line_boxes]
        stats = [self._line_fragment_stats(image, box) for box in boxes]
        merge_target: dict[int, int] = {}
        drop: set[int] = set()

        # 1) Fragment whose crop boundary passes through glyph ink -> merge it
        # into the stronger adjacent line instead of deleting real pixels.
        for i, st in enumerate(stats):
            ink = max(1.0, st["ink"])
            candidates: list[int] = []

            if i + 1 < len(stats):
                nxt = stats[i + 1]
                if (
                    st["bottom_edge"] >= 0.45
                    and nxt["ink"] >= ink * 1.55
                    and nxt["height"] >= max(8, int(st["height"] * 0.60))
                ):
                    candidates.append(i + 1)

            if i > 0:
                prv = stats[i - 1]
                if (
                    st["top_edge"] >= 0.45
                    and prv["ink"] >= ink * 1.55
                    and prv["height"] >= max(8, int(st["height"] * 0.60))
                ):
                    candidates.append(i - 1)

            if candidates:
                merge_target[i] = max(candidates, key=lambda j: stats[j]["ink"])

        # Resolve merge chains (A -> B -> C) to one stable root.
        def root(index: int) -> int:
            seen = set()
            while index in merge_target and index not in seen:
                seen.add(index)
                index = merge_target[index]
            return index

        merge_target = {i: root(t) for i, t in merge_target.items()}

        # 2) Internal sliver with little ink and no evidence of being a cut glyph
        # is true noise. Keep real short lines such as "1)" by requiring BOTH a
        # very small height and very low ink relative to neighbours.
        for i in range(1, len(stats) - 1):
            if i in merge_target:
                continue
            st = stats[i]
            left = stats[i - 1]
            right = stats[i + 1]
            ref_h = float(np.median([left["height"], right["height"]]))
            ref_ink = max(left["ink"], right["ink"], 1.0)

            if (
                st["height"] < max(7.0, ref_h * 0.38)
                and st["ink"] < ref_ink * 0.24
                and st["top_edge"] < 0.38
                and st["bottom_edge"] < 0.38
            ):
                drop.add(i)

        groups: dict[int, list[int]] = {}
        for i in range(len(boxes)):
            if i in drop:
                continue
            target = root(i) if i in merge_target else i
            if target in drop:
                continue
            groups.setdefault(target, []).append(i)

        repaired: list[list[int]] = []
        for _, indices in sorted(groups.items(), key=lambda kv: min(kv[1])):
            members = [boxes[i] for i in indices]
            repaired.append([
                min(b[0] for b in members),
                min(b[1] for b in members),
                max(b[2] for b in members),
                max(b[3] for b in members),
            ])

        if repaired:
            repaired.sort(key=lambda b: (b[1], b[0]))
            return repaired

        # Extremely rare fallback: preserve the strongest line rather than
        # returning an empty list.
        best = int(np.argmax([st["ink"] for st in stats]))
        return [boxes[best]]


    def _resolve_line_box_overlaps(self, boxes: list[list[int]]) -> list[list[int]]:
        """Guarantee that adjacent OCR rows never share source pixels.

        V9 only repaired small overlaps. The real debug output showed 10 px
        overlaps between 20-30 px text rows, which is enough for VietOCR to see
        parts of the neighbouring sentence. V10 makes non-overlap an invariant.
        """
        if len(boxes) <= 1:
            return boxes

        out = [list(map(int, b)) for b in sorted(boxes, key=lambda b: (b[1], b[0]))]
        for i in range(len(out) - 1):
            a, b = out[i], out[i + 1]
            if a[3] <= b[1]:
                continue

            # Split between the row centres. This is more stable than using the
            # overlap midpoint when one bbox is much taller because of accents.
            ac = (a[1] + a[3]) / 2.0
            bc = (b[1] + b[3]) / 2.0
            split_y = int(round((ac + bc) / 2.0))

            # Preserve at least 4 px for either crop. If geometry is extremely
            # broken, fall back to the midpoint of the overlapping edges.
            low = a[1] + 4
            high = b[3] - 4
            if low <= high:
                split_y = max(low, min(high, split_y))
            else:
                split_y = int(round((a[3] + b[1]) / 2.0))

            a[3] = max(a[1] + 1, split_y)
            b[1] = min(b[3] - 1, split_y)

        # Final defensive pass: no positive vertical intersection is allowed.
        for i in range(len(out) - 1):
            if out[i][3] > out[i + 1][1]:
                cut = int(round((out[i][3] + out[i + 1][1]) / 2.0))
                out[i][3] = cut
                out[i + 1][1] = cut
        return [b for b in out if b[3] - b[1] >= 4 and b[2] > b[0]]

    def _drop_post_overlap_slivers(self, image: np.ndarray, line_boxes: list[list[int]]) -> list[list[int]]:
        """Drop razor-thin rows that are created *by overlap resolution*.

        V10 correctly made rows non-overlapping, but an overlap cut can leave a
        6-10 px strip between two real ~30-40 px text rows. VietOCR then expands
        that strip into hallucinated English words such as MANATIONALIZATION.
        Such strips are not physical text lines: they are just the top/bottom
        residue of a neighbouring row. Run this guard after overlap repair.
        """
        if len(line_boxes) <= 1:
            return line_boxes

        boxes = [list(map(int, b)) for b in sorted(line_boxes, key=lambda b: (b[1], b[0]))]
        heights = [max(0, b[3] - b[1]) for b in boxes]
        stats = [self._line_fragment_stats(image, b) for b in boxes]
        drop: set[int] = set()

        for i, (box, h) in enumerate(zip(boxes, heights)):
            neighbours = []
            if i > 0:
                neighbours.append(heights[i - 1])
            if i + 1 < len(boxes):
                neighbours.append(heights[i + 1])
            if not neighbours:
                continue

            ref_h = float(np.median([v for v in neighbours if v > 0])) if any(v > 0 for v in neighbours) else 0.0
            if ref_h <= 0:
                continue

            # Absolute floor catches the 6/9 px artefacts from the real V10
            # debug output. Relative floor adapts to larger scans.
            thin_limit = max(10.0, ref_h * 0.34)
            if h >= thin_limit:
                continue

            # A genuine short line may still contain a healthy amount of ink.
            # A shave-off strip normally has little ink compared with either
            # neighbour and/or has ink cut by one of its Y boundaries.
            neighbour_inks = []
            if i > 0:
                neighbour_inks.append(stats[i - 1]["ink"])
            if i + 1 < len(boxes):
                neighbour_inks.append(stats[i + 1]["ink"])
            ref_ink = max(neighbour_inks or [1.0])
            st = stats[i]
            cut_edge = max(st["top_edge"], st["bottom_edge"]) >= 0.34
            low_ink = st["ink"] < max(1.0, ref_ink * 0.34)

            # If it is extremely thin, geometry alone is enough. Otherwise
            # require supporting ink evidence to avoid deleting a real caption.
            if h <= 7 or low_ink or cut_edge:
                drop.add(i)

        kept = [b for i, b in enumerate(boxes) if i not in drop]
        return kept if kept else boxes

    # =========================================================
    # MAIN
    # =========================================================

    def split_block(self, image: np.ndarray, box: list) -> list:
        x1, y1, x2, y2 = map(int, box)
        image_h, image_w = image.shape[:2]

        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(image_w, x2), min(image_h, y2)
        width, height = x2 - x1, y2 - y1

        if width <= 0 or height <= 0:
            return [box]

        crop = image[y1:y2, x1:x2]
        gray = (
            cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            if crop.ndim == 3
            else crop.copy()
        )

        original_binary = self._binarize(gray)
        binary, angle, inverse_matrix = self._deskew_crop(gray)
        projection = np.sum(binary > 0, axis=1).astype(np.float32)
        split_points = self._find_split_points(projection, binary=binary)

        if not split_points:
            return [[x1, y1, x2, y2]]

        boundaries = [0, *split_points, height]
        line_boxes = []

        for i in range(len(boundaries) - 1):
            start_y, end_y = boundaries[i], boundaries[i + 1]
            if end_y - start_y < 4:
                continue

            line_box = self._map_line_box_by_ink(
                original_binary=original_binary,
                # Ownership intervals must be disjoint. Padding is applied
                # *inside* _map_line_box_by_ink and is clipped to these bounds.
                start_y=max(0, start_y),
                end_y=min(height, end_y),
                width=width,
                height=height,
                inverse_matrix=inverse_matrix,
                offset_x=x1,
                offset_y=y1,
                angle=angle,
            )
            line_boxes.append(line_box)

        line_boxes = self._filter_false_line_fragments(image, line_boxes)
        line_boxes = self._resolve_line_box_overlaps(line_boxes)
        # V11: overlap repair itself can create razor-thin residue rows. Filter
        # once more *after* cutting, then re-assert non-overlap.
        line_boxes = self._drop_post_overlap_slivers(image, line_boxes)
        line_boxes = self._resolve_line_box_overlaps(line_boxes)

        # Nếu một split giả bị loại và chỉ còn 1 line hợp lệ thì phải giữ line
        # đó. Không được quay lại full block, nếu không VietOCR lại nhìn thấy
        # phần fragment vừa loại.
        return line_boxes if line_boxes else [[x1, y1, x2, y2]]
