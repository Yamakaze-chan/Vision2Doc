import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    if image.ndim == 2:
        return image.copy()
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def adaptive_binarize(
    image: np.ndarray,
    block_size: int = 31,
    c: int = 15,
) -> np.ndarray:
    """
    Dành cho line splitter / contour / OCR thử nghiệm.
    KHÔNG dùng binary image làm input mặc định cho PP-DocLayout.
    """
    gray = to_gray(image)

    block_size = max(3, int(block_size))
    if block_size % 2 == 0:
        block_size += 1

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        int(c),
    )


def otsu_binarize(image: np.ndarray) -> np.ndarray:
    gray = to_gray(image)
    _, binary = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return binary
