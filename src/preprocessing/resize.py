import cv2
import numpy as np


def upscale_image(
    image: np.ndarray,
    scale: float = 1.75,
    max_long_side: int = 2200,
) -> np.ndarray:
    """
    Phóng to ảnh cho layout detector.

    - Chỉ resize khi scale > 1.
    - Giới hạn cạnh dài để tránh tăng RAM/CPU quá mức.
    - INTER_CUBIC phù hợp với chữ nhỏ hơn INTER_NEAREST.
    """
    if image is None or image.size == 0:
        return image

    if scale <= 1.0:
        return image.copy()

    h, w = image.shape[:2]
    target_w = max(1, int(round(w * scale)))
    target_h = max(1, int(round(h * scale)))

    long_side = max(target_w, target_h)
    if max_long_side and long_side > max_long_side:
        ratio = float(max_long_side) / float(long_side)
        target_w = max(1, int(round(target_w * ratio)))
        target_h = max(1, int(round(target_h * ratio)))

    if target_w == w and target_h == h:
        return image.copy()

    return cv2.resize(
        image,
        (target_w, target_h),
        interpolation=cv2.INTER_CUBIC,
    )
