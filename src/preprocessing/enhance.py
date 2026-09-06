import cv2
import numpy as np


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 1.8,
    tile_grid_size=(8, 8),
    mix: float = 0.70,
) -> np.ndarray:
    """
    Tăng tương phản cục bộ trên kênh sáng LAB.
    mix < 1 giúp hạn chế noise/nét giả trên nền giấy.
    """
    if image is None or image.size == 0:
        return image

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=float(clip_limit),
        tileGridSize=tuple(tile_grid_size),
    )
    enhanced_l = clahe.apply(l_channel)

    mix = max(0.0, min(1.0, float(mix)))
    enhanced_l = cv2.addWeighted(
        l_channel,
        1.0 - mix,
        enhanced_l,
        mix,
        0,
    )

    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def sharpen_image(
    image: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.60,
) -> np.ndarray:
    """
    Unsharp mask nhẹ. Không nên tăng amount quá mạnh với chữ nhỏ/công thức.
    """
    if image is None or image.size == 0:
        return image

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=float(sigma),
        sigmaY=float(sigma),
    )

    return cv2.addWeighted(
        image,
        1.0 + float(amount),
        blurred,
        -float(amount),
        0,
    )


def denoise_image(
    image: np.ndarray,
    strength: float = 3.0,
) -> np.ndarray:
    """
    Khử nhiễu nhẹ. Không bật mặc định vì có thể làm mất nét chữ/công thức nhỏ.
    """
    if image is None or image.size == 0:
        return image

    s = float(strength)
    return cv2.fastNlMeansDenoisingColored(
        image,
        None,
        h=s,
        hColor=s,
        templateWindowSize=7,
        searchWindowSize=21,
    )
