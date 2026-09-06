from dataclasses import dataclass, field
from typing import Sequence, Tuple

import numpy as np

from .resize import upscale_image
from .illumination import normalize_illumination
from .enhance import apply_clahe, sharpen_image, denoise_image


@dataclass
class PreprocessConfig:
    """
    Pipeline dành riêng cho input PP-DocLayout.

    Chỉ chứa các step có thể map bbox ngược về ảnh gốc bằng scale X/Y.
    Deskew nằm ở module riêng vì rotation cần affine mapping.
    """
    steps: Sequence[str] = field(
        default_factory=lambda: (
            "resize",
            "illumination",
            "clahe",
            "sharpen",
        )
    )

    resize_scale: float = 1.75
    resize_max_long_side: int = 2200

    illumination_blur_ratio: float = 0.035
    illumination_weight: float = 0.82

    clahe_clip_limit: float = 1.8
    clahe_grid_size: Tuple[int, int] = (8, 8)
    clahe_mix: float = 0.70

    sharpen_sigma: float = 1.0
    sharpen_amount: float = 0.60

    denoise_strength: float = 3.0


class ImagePreprocessor:
    VALID_STEPS = {
        "resize",
        "illumination",
        "clahe",
        "sharpen",
        "denoise",
    }

    def __init__(self, config=None):
        self.config = config or PreprocessConfig()
        self._validate_steps()

    def _validate_steps(self):
        unknown = set(self.config.steps) - self.VALID_STEPS
        if unknown:
            raise ValueError(
                "Unknown preprocessing steps: "
                + ", ".join(sorted(unknown))
            )

    def process(self, image: np.ndarray) -> np.ndarray:
        if image is None:
            raise ValueError("Image cannot be None.")

        result = image.copy()

        for step in self.config.steps:
            if step == "resize":
                result = upscale_image(
                    result,
                    scale=self.config.resize_scale,
                    max_long_side=self.config.resize_max_long_side,
                )

            elif step == "illumination":
                result = normalize_illumination(
                    result,
                    blur_ratio=self.config.illumination_blur_ratio,
                    normalized_weight=self.config.illumination_weight,
                )

            elif step == "clahe":
                result = apply_clahe(
                    result,
                    clip_limit=self.config.clahe_clip_limit,
                    tile_grid_size=self.config.clahe_grid_size,
                    mix=self.config.clahe_mix,
                )

            elif step == "sharpen":
                result = sharpen_image(
                    result,
                    sigma=self.config.sharpen_sigma,
                    amount=self.config.sharpen_amount,
                )

            elif step == "denoise":
                result = denoise_image(
                    result,
                    strength=self.config.denoise_strength,
                )

        return result

    __call__ = process
