"""
Descripttion:
version:
Author: xiaoshuyui
email: guchengxi1994@qq.com
Date: 2022-07-09 08:43:17
LastEditors: xiaoshuyui
LastEditTime: 2022-07-12 19:50:25
"""

import os

import numpy as np
from skimage import io, transform

from mltools.augmentation import NullableNdArray, PathOrNdarray
from mltools.log.logger import logger


def img_rotation(
    ori_img: PathOrNdarray, angle: float = 30, resize: bool = False
) -> NullableNdArray:
    if isinstance(ori_img, str):
        if os.path.exists(ori_img):
            img = io.imread(ori_img)
        else:
            logger.error("Original image not found")
            return None
    elif isinstance(ori_img, np.ndarray):
        img = ori_img
    else:
        logger.error(
            f"Parameter ori_img type error, expected a string or ndarray, got {type(ori_img)}"
        )
        return None

    rotated_image = transform.rotate(
        img, angle=angle, resize=resize, preserve_range=True
    )

    # Ensure the output values are within the valid range for uint8
    return np.array(rotated_image, dtype=np.uint8)
