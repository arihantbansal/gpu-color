"""Conversions between sRGB (0 to 1), OKLab, and CIELAB. Every array is rows of three."""

from __future__ import annotations

import numpy as np

LINEAR_TO_LMS = np.array(
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
LMS_TO_OKLAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ]
)
XYZ_TO_LINEAR = np.array(
    [
        [3.240625477320053, -1.537207972210319, -0.498628598698248],
        [-0.968930714729320, 1.875756060885241, 0.041517523842954],
        [0.055710120445511, -0.204021050598487, 1.056995942254388],
    ]
)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0, 1)
    return np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear)


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    return np.cbrt(linear @ LINEAR_TO_LMS.T) @ LMS_TO_OKLAB.T


def oklab_to_srgb(oklab: np.ndarray) -> np.ndarray:
    lms = (oklab @ np.linalg.inv(LMS_TO_OKLAB).T) ** 3
    return linear_to_srgb(lms @ np.linalg.inv(LINEAR_TO_LMS).T)


def cielab_to_srgb(lab: np.ndarray) -> np.ndarray:
    fy = (lab[:, 0] + 16) / 116
    f = np.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], axis=1)
    xyz = np.where(f > 6 / 29, f**3, (f - 16 / 116) / 7.787) * [0.95047, 1, 1.08883]
    return linear_to_srgb(xyz @ XYZ_TO_LINEAR.T)
