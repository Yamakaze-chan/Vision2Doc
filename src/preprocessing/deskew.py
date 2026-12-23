import cv2
import numpy as np


def estimate_skew_angle(
    image: np.ndarray,
    max_angle: float = 5.0,
) -> float:
    """
    Ước lượng góc nghiêng nhỏ dựa trên Hough lines.
    Module độc lập; KHÔNG bật trong layout pipeline mặc định vì rotation
    làm thay đổi hệ tọa độ và cần affine mapping ngược.
    """
    if image is None or image.size == 0:
        return 0.0

    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.ndim == 3
        else image.copy()
    )
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)

    h, w = gray.shape[:2]
    min_line_length = max(40, int(w * 0.12))

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=60,
        minLineLength=min_line_length,
        maxLineGap=20,
    )

    if lines is None:
        return 0.0

    angles = []
    for line in lines:
        x1, y1, x2, y2 = np.asarray(line).reshape(-1)[:4]
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0:
            continue

        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -max_angle <= angle <= max_angle:
            angles.append(angle)

    if not angles:
        return 0.0

    angle = float(np.median(angles))
    return 0.0 if abs(angle) < 0.15 else angle


def deskew_image(
    image: np.ndarray,
    max_angle: float = 5.0,
) -> np.ndarray:
    if image is None or image.size == 0:
        return image

    angle = estimate_skew_angle(image, max_angle=max_angle)
    if abs(angle) < 0.01:
        return image.copy()

    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)

    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)

    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]

    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
