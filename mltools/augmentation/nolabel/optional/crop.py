"""
Descripttion:
version:
Author: xiaoshuyui
email: guchengxi1994@qq.com
Date: 2022-07-09 08:43:17
LastEditors: xiaoshuyui
LastEditTime: 2022-07-12 19:51:29
"""

import numpy as np
import skimage.util.noise as snoise

from mltools.utils.generate_polygon import generate_polygon, generate_rectangle


def _apply_noise(img_shape, mask):
    """Apply salt-and-pepper noise to the masked region."""
    noised_mask = np.ones(img_shape) * 255
    noised_mask = snoise.random_noise(noised_mask, "s&p") * 255
    noised_mask = np.array(noised_mask * (1 - mask), dtype=np.uint8)
    return noised_mask


def rectangle_crop(img: np.ndarray, start_point: tuple = None, noise=False):
    """
    对图像进行矩形裁剪，保留矩形区域外的内容。

    参数:
        img (np.ndarray): 输入图像，形状为 (H, W) 或 (H, W, C)。
        start_point (tuple, optional): 矩形起始点坐标 (x, y)，默认为 None 表示随机生成。
        noise (bool): 是否在被遮挡区域添加噪声，默认为 False。

    返回:
        np.ndarray: 裁剪后的图像。
    """
    img_shape = img.shape
    mask = generate_rectangle(img_shape, start_point)
    mask = (mask != 255).astype(np.uint8)  # 反转掩码逻辑，使矩形区域外为1，区域内为0

    if noise:
        noised_mask = _apply_noise(img_shape, mask)
        return img * mask + noised_mask

    return img * mask


def polygon_crop(
    img: np.ndarray, start_point: tuple = None, convex_hull=False, noise=False
):
    """
    对图像进行多边形裁剪，保留多边形区域外的内容。

    参数:
        img (np.ndarray): 输入图像，形状为 (H, W) 或 (H, W, C)。
        start_point (tuple, optional): 多边形起始点坐标 (x, y)，默认为 None 表示随机生成。
        convex_hull (bool): 是否使用凸包生成多边形，默认为 False。
        noise (bool): 是否在被遮挡区域添加噪声，默认为 False。

    返回:
        np.ndarray: 裁剪后的图像。
    """
    img_shape = img.shape
    mask = generate_polygon(img_shape, start_point, convex_hull)
    mask = (mask != 255).astype(np.uint8)  # 反转掩码逻辑，使多边形区域外为1，区域内为0

    if noise:
        noised_mask = _apply_noise(img_shape, mask)
        return img * mask + noised_mask

    return img * mask


def multi_rectangle_crop(img: np.ndarray, number: int = 1, noise=False):
    """
    对图像进行多个矩形裁剪，保留所有矩形区域外的内容。

    参数:
        img (np.ndarray): 输入图像，形状为 (H, W) 或 (H, W, C)。
        number (int): 要生成的矩形数量，默认为 1。
        noise (bool): 是否在被遮挡区域添加噪声，默认为 False。

    返回:
        np.ndarray: 裁剪后的图像。
    """
    img_shape = img.shape
    mask = np.zeros(img_shape, dtype=np.uint8)
    for _ in range(number):
        mask += generate_rectangle(img_shape)
    mask = (mask != 255).astype(
        np.uint8
    )  # 反转掩码逻辑，使所有矩形区域外为1，区域内为0

    if noise:
        noised_mask = _apply_noise(img_shape, mask)
        return img * mask + noised_mask

    return img * mask


def multi_polygon_crop(
    img: np.ndarray, number: int = 1, noise=False, convex_hull=False
):
    """
    对图像进行多个多边形裁剪，保留所有多边形区域外的内容。

    参数:
        img (np.ndarray): 输入图像，形状为 (H, W) 或 (H, W, C)。
        number (int): 要生成的多边形数量，默认为 1。
        noise (bool): 是否在被遮挡区域添加噪声，默认为 False。
        convex_hull (bool): 是否使用凸包生成多边形，默认为 False。

    返回:
        np.ndarray: 裁剪后的图像。
    """
    img_shape = img.shape
    mask = np.zeros(img_shape, dtype=np.uint8)
    for _ in range(number):
        mask += generate_polygon(img_shape, convex_hull=convex_hull)
    mask = (mask != 255).astype(
        np.uint8
    )  # 反转掩码逻辑，使所有多边形区域外为1，区域内为0

    if noise:
        noised_mask = _apply_noise(img_shape, mask)
        return img * mask + noised_mask

    return img * mask
