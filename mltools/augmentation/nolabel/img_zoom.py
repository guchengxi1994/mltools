import os
import random

import numpy as np
from scipy import ndimage
from skimage import io

from mltools.augmentation import NullableNdArray, PathOrNdarray
from mltools.log.logger import logger


def img_zoom(ori_img: PathOrNdarray, size: float = 1.2) -> NullableNdArray:
    """size : The zoom factor along the axes, default 0.8~1.8"""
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
            "parameter oriImg type error,expected a string or ndarray,got {}".format(
                type(ori_img)
            )
        )
        return None

    try:
        size = float(size)
    except (ValueError, TypeError):
        logger.warning("input {} type error ,got {}.".format("size", type(size)))
        size = random.uniform(0.8, 1.8)
        size = round(size, 2)

    return _get_zoomed_img(img, size)


def _get_zoomed_img(img: np.ndarray, size: float) -> np.ndarray:
    """original function is https://github.com/guchengxi1994/mask2json/blob/d361f91af3b80fb4f6de9060cdd8bcd18c4d0891/convertmask/utils/auglib/imgAug.py#L48

    original function was using `opencv-python`(cv2), this is using `numpy`,`skimage` and `scipy`
    """
    if size <= 0:
        raise ValueError("Size must be a positive number.")

    ori_img_shape = img.shape
    img_depth = 1 if len(ori_img_shape) == 2 else ori_img_shape[2]

    # Zoom the image
    if img_depth == 3:
        zoom_img = ndimage.zoom(img, (size, size, 1), order=1)
    else:
        zoom_img = ndimage.zoom(img, size)

    zoom_img_shape = zoom_img.shape

    if size > 1:
        v_dis = zoom_img_shape[0] - ori_img_shape[0]
        h_dis = zoom_img_shape[1] - ori_img_shape[1]

        v_dis_half = v_dis // 2
        h_dis_half = h_dis // 2

        # Corrected slicing logic
        res = zoom_img[
            v_dis_half : v_dis_half + ori_img_shape[0],
            h_dis_half : h_dis_half + ori_img_shape[1],
        ]
    elif size < 1:
        v_dis = abs(zoom_img_shape[0] - ori_img_shape[0])
        h_dis = abs(zoom_img_shape[1] - ori_img_shape[1])
        v_dis_half = v_dis // 2
        h_dis_half = h_dis // 2

        pad_width = ((v_dis_half, v_dis - v_dis_half), (h_dis_half, h_dis - h_dis_half))
        if img_depth == 3:
            pad_width = pad_width + ((0, 0),)  # Add zero padding for channels

        res = np.pad(zoom_img, pad_width, mode="constant")
    else:
        res = img

    # Ensure the output dtype matches the input
    return res.astype(img.dtype)
