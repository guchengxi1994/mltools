import os

import numpy as np
from skimage import io, transform

from mltools.augmentation import NullableNdArray, PathOrNdarray
from mltools.log.logger import logger


def img_translation(
    ori_img: PathOrNdarray, th: int = 0, tv: int = 0
) -> NullableNdArray:
    """图像平移"""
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
            "parameter ori_img type error,expected a string or ndarray,got {}".format(
                type(ori_img)
            )
        )
        return None

    img_shape = img.shape

    # Allow negative translations for shifting in all directions
    if th == 0:
        trans_h = np.random.randint(
            -int(0.5 * img_shape[1]), int(0.5 * img_shape[1]) + 1
        )
    else:
        trans_h = th

    if tv == 0:
        trans_v = np.random.randint(
            -int(0.5 * img_shape[0]), int(0.5 * img_shape[0]) + 1
        )
    else:
        trans_v = tv

    tf_trans = transform.SimilarityTransform(translation=[trans_h, trans_v])

    img = transform.warp(img, tf_trans.inverse, preserve_range=True)
    return np.array(img, dtype=np.uint8)
