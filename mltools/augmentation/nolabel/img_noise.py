import os

import numpy as np
import skimage.util.noise as snoise
from skimage import io

from mltools.augmentation import NullableNdArray, PathOrNdarray
from mltools.log.logger import logger


def img_noise(ori_img: PathOrNdarray, noise_types: list = None) -> NullableNdArray:
    """
    对图像添加随机噪声

    该函数可以对输入图像随机应用多种类型的噪声，包括高斯噪声、泊松噪声、椒盐噪声和斑点噪声。
    噪声类型会随机选择应用，最终返回添加噪声后的图像。

    参数:
        ori_img (PathOrNdarray): 原始图像路径字符串或numpy数组格式的图像数据
        noise_types (list, optional): 要考虑应用的噪声类型列表，默认为["gaussian", "poisson", "s&p", "speckle"]

    返回:
        NullableNdArray: 添加噪声后的图像数组，如果处理失败则返回None
    """
    if noise_types is None:
        noise_types = ["gaussian", "poisson", "s&p", "speckle"]

    # 随机选择要应用的噪声类型
    selected_noise_flags = np.random.randint(2, size=len(noise_types)).tolist()
    selected_noise_pairs = list(zip(noise_types, selected_noise_flags))

    # 加载图像数据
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
            "parameter ori_img type error, expected a string or ndarray, got {}".format(
                type(ori_img)
            )
        )
        return None

    # 应用选中的噪声类型
    for noise_type, apply_flag in selected_noise_pairs:
        if apply_flag != 0:
            img = snoise.random_noise(img, mode=noise_type)

    # 确保图像值在正确范围内并转换为uint8格式
    img = np.clip(img, 0, 1)  # 将值限制在[0, 1]范围内避免溢出
    img = (img * 255).astype(np.uint8)

    return img
