import os
from typing import List

import numpy as np
from skimage import io

from mltools.augmentation import NullableNdArray, PathOrNdarray
from mltools.log.logger import logger


def img_flip(
    ori_img: PathOrNdarray, flip_list: List[int] = None
) -> List[NullableNdArray]:
    """
    对输入图像执行指定的翻转操作

    参数:
        ori_img (PathOrNdarray): 原始图像路径字符串或numpy数组
        flip_list (List[int]): 翻转操作列表，包含1(水平翻转), 0(垂直翻转), -1(水平垂直翻转)
                              默认为[1, 0, -1]，即执行所有三种翻转

    返回:
        List[NullableNdArray]: 翻转后的图像列表，顺序与flip_list中指定的操作对应。
                              如果输入无效或处理失败，返回空列表
    """
    if flip_list is None:
        flip_list = [1, 0, -1]

    # 验证翻转操作码的有效性
    valid_flips = {1, 0, -1}
    if not all(flip in valid_flips for flip in flip_list):
        logger.error(
            "flip_list contains invalid flip codes. Expected values: 1, 0, -1."
        )
        return []

    # 加载图像数据
    img = None
    if isinstance(ori_img, str):
        if not os.path.exists(ori_img):
            logger.error("Original image not found")
            return []
        try:
            img = io.imread(ori_img)
        except Exception as e:
            logger.error(f"Failed to read image: {e}")
            return []
    elif isinstance(ori_img, np.ndarray):
        img = ori_img
    else:
        logger.error(
            f"parameter ori_img type error, expected a string or ndarray, got {type(ori_img)}"
        )
        return []

    results = []

    # 根据flip_list中的操作码执行相应的图像翻转
    if 1 in flip_list:
        h_flip = np.fliplr(img)
        results.append(h_flip)

    if 0 in flip_list:
        v_flip = np.flipud(img)
        results.append(v_flip)

    if -1 in flip_list:
        hv_flip = np.flipud(np.fliplr(img))
        results.append(hv_flip)

    return results
