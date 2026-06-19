from __future__ import annotations

import cv2
import numpy as np


class AdaptiveRoiEnhancer:
    def __init__(self, gamma: float = 1.3, clahe_clip_limit: float = 2.0, clahe_tile_grid: int = 8):
        self.gamma = gamma
        self.clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit, tileGridSize=(clahe_tile_grid, clahe_tile_grid))

    def enhance(self, image: np.ndarray | None) -> np.ndarray | None:
        if image is None or image.size == 0:
            return image

        image_float = image.astype(np.float32) / 255.0
        gamma_corrected = np.power(image_float, 1.0 / self.gamma)
        gamma_corrected = np.clip(gamma_corrected * 255.0, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(gamma_corrected, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        enhanced_l = self.clahe.apply(l_channel)
        merged = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
