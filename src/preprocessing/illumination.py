import cv2
import numpy as np


def normalize_illumination(
    image: np.ndarray,
    blur_ratio: float = 0.035,
    normalized_weight: float = 0.82,
) -> np.ndarray:
    """
    Chuẩn hóa nền sáng/tối không đều nhưng vẫn giữ ảnh BGR.

    Hữu ích với ảnh chụp điện thoại có bóng, nền giấy ngả xám/vàng.
    Không threshold ảnh nên an toàn hơn cho deep-learning layout detector.
    """
    if image is None or image.size == 0:
        return image

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    h, w = l_channel.shape[:2]
    sigma = max(5.0, min(h, w) * float(blur_ratio))

    background = cv2.GaussianBlur(
        l_channel,
        (0, 0),
        sigmaX=sigma,
        sigmaY=sigma,
    )
    background = np.maximum(background, 1)

    normalized = cv2.divide(
        l_channel,
        background,
        scale=235,
    )

    normalized_weight = max(0.0, min(1.0, float(normalized_weight)))
    blended = cv2.addWeighted(
        normalized,
        normalized_weight,
        l_channel,
        1.0 - normalized_weight,
        0,
    )

    result_lab = cv2.merge((blended, a_channel, b_channel))
    return cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)
