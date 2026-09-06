import cv2
import numpy as np


class TextLineSplitter:
    def __init__(
        self,
        max_skew_angle: float = 3.0,
        skew_step: float = 0.5,
        valley_ratio: float = 0.30,
        min_line_height_ratio: float = 0.01,
        padding_y: int = 2,
        gap_threshold_ratio: float = 0.12,
        min_segment_ink_ratio: float = 0.025,
    ):
        self.max_skew_angle = max_skew_angle
        self.skew_step = skew_step
        self.valley_ratio = valley_ratio
        self.min_line_height_ratio = min_line_height_ratio
        self.padding_y = padding_y
        self.gap_threshold_ratio = gap_threshold_ratio
        self.min_segment_ink_ratio = min_segment_ink_ratio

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
        - một bbox chứa cả dòng cuối Câu 3 + tiêu đề Câu 4;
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

    def _find_split_points(self, projection: np.ndarray) -> list[int]:
        """
        V4: kết hợp strong gaps + weak valleys.

        Strong gap cứu các dòng bị bỏ như "Câu 4" và multi-line table cells.
        Valley giữ recall khi hai dòng nằm sát nhau.
        """
        h = len(projection)
        if h < 10:
            return []

        strong = self._find_gap_split_points(projection)
        weak = self._find_valley_split_points(projection)

        points = self._cluster_points([*strong, *weak], h)
        points = self._prune_artifact_splits(projection, points)

        if not points:
            return []

        min_distance = max(5, int(round(h * 0.05)))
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

    def _map_line_box(
        self,
        start_y: int,
        end_y: int,
        width: int,
        height: int,
        inverse_matrix: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> list[int]:
        points = np.array(
            [[0, start_y], [width, start_y], [0, end_y], [width, end_y]],
            dtype=np.float32,
        ).reshape(-1, 1, 2)

        transformed = cv2.transform(points, inverse_matrix).reshape(-1, 2)
        ux1, uy1 = np.floor(np.min(transformed, axis=0)).astype(int)
        ux2, uy2 = np.ceil(np.max(transformed, axis=0)).astype(int)

        return [
            offset_x + max(0, ux1),
            offset_y + max(0, uy1),
            offset_x + min(width, ux2),
            offset_y + min(height, uy2),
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
        Loại các line giả do projection cắt xuyên một dòng chữ thật.

        Sửa trực tiếp các lỗi kiểu:
        - "THÔNG BÁO" bị tách thành một mảnh trên -> VietOCR đọc thành dãy số;
        - "Kết quả kiểm nghiệm..." bị tách phần đầu nét chữ thành một dòng rác;
        - cell bảng có một line 12-20 px nằm giữa hai line thật.

        Không dựa vào nội dung OCR nên vẫn an toàn với mã số thật.
        """
        if len(line_boxes) <= 1:
            return line_boxes

        stats = [self._line_fragment_stats(image, box) for box in line_boxes]
        drop = set()

        # 1) Fragment bị cắt xuyên nét chữ ở biên dưới/trên.
        # Một line hoàn chỉnh thường có khoảng trắng ở mép crop; line bị cắt giữa
        # thân chữ có edge ink rất cao và lượng ink nhỏ hơn line kế bên.
        for i, st in enumerate(stats):
            ink = max(1.0, st["ink"])

            if i + 1 < len(stats):
                nxt = stats[i + 1]
                if (
                    st["bottom_edge"] >= 0.45
                    and nxt["ink"] >= ink * 1.8
                    and nxt["height"] >= max(8, int(st["height"] * 0.65))
                ):
                    drop.add(i)

            if i > 0:
                prv = stats[i - 1]
                if (
                    st["top_edge"] >= 0.45
                    and prv["ink"] >= ink * 1.8
                    and prv["height"] >= max(8, int(st["height"] * 0.65))
                ):
                    drop.add(i)

        # 2) Sliver nội bộ rất mỏng nằm giữa hai line thật.
        # Đây là lỗi thường gặp với dấu tiếng Việt hoặc khoảng trắng trong glyph.
        for i in range(1, len(stats) - 1):
            if i in drop:
                continue

            st = stats[i]
            left = stats[i - 1]
            right = stats[i + 1]
            ref_h = float(np.median([left["height"], right["height"]]))
            ref_ink = max(left["ink"], right["ink"], 1.0)

            if (
                st["height"] < max(8.0, ref_h * 0.45)
                and st["ink"] < ref_ink * 0.35
            ):
                drop.add(i)

        kept = [box for i, box in enumerate(line_boxes) if i not in drop]

        if kept:
            return kept

        # Fallback cực hiếm: giữ line có nhiều ink nhất thay vì trả rỗng.
        best = int(np.argmax([st["ink"] for st in stats]))
        return [line_boxes[best]]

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

        binary, angle, inverse_matrix = self._deskew_crop(gray)
        projection = np.sum(binary > 0, axis=1).astype(np.float32)
        split_points = self._find_split_points(projection)

        if not split_points:
            return [[x1, y1, x2, y2]]

        boundaries = [0, *split_points, height]
        line_boxes = []

        for i in range(len(boundaries) - 1):
            start_y, end_y = boundaries[i], boundaries[i + 1]
            if end_y - start_y < 4:
                continue

            line_box = self._map_line_box(
                start_y=max(0, start_y - self.padding_y),
                end_y=min(height, end_y + self.padding_y),
                width=width,
                height=height,
                inverse_matrix=inverse_matrix,
                offset_x=x1,
                offset_y=y1,
            )
            line_boxes.append(line_box)

        line_boxes = self._filter_false_line_fragments(image, line_boxes)

        # Nếu một split giả bị loại và chỉ còn 1 line hợp lệ thì phải giữ line
        # đó. Không được quay lại full block, nếu không VietOCR lại nhìn thấy
        # phần fragment vừa loại.
        return line_boxes if line_boxes else [[x1, y1, x2, y2]]
