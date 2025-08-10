"""this file is modified from https://github.com/cedricporter/EffectLab/blob/master/EffectLab/Effect.py"""

import operator
import os
import random
from math import sqrt

import numpy as np
from PIL import Image
from skimage import io

from mltools.log.logger import logger


def _div(t: list, v):
    tmp = np.array(t)
    tmp = tmp / v
    return tmp.astype(np.uint8).tolist()


def warp(x, y, r, center: tuple = None, mouse: tuple = None):
    """
    对图像坐标进行变形处理，模拟图像中某个区域被拖拽的效果。

    参数:
        x (float): 原始点的 x 坐标。
        y (float): 原始点的 y 坐标。
        r (float): 变形影响的半径。
        center (tuple): 变形中心点坐标，默认为 (130, 120)。
        mouse (tuple): 模拟鼠标拖拽目标点坐标，默认为 (130, 50)。

    返回:
        tuple: 经过变形计算后的新坐标 (u, v)。
    """
    if center is None:
        center = (130, 120)
    if mouse is None:
        mouse = (130, 50)
    cx, cy = center
    mx, my = mouse

    # 计算当前点到中心点和鼠标点的距离
    dis_x_c = sqrt((x - cx) ** 2 + (y - cy) ** 2)
    dis_m_c = sqrt((x - mx) ** 2 + (y - my) ** 2)

    # 计算变形因子的分母，并防止除以零
    div = float(r**2 - dis_x_c**2 + dis_m_c**2)
    # Improved zero division protection
    if abs(div) < 1e-10:
        div = 1e-10 if div >= 0 else -1e-10
    factor = ((r**2 - dis_x_c**2) / div) ** 2

    # 根据变形因子计算新坐标
    u = x - factor * (mx - cx)
    v = y - factor * (my - cy)

    return u, v


def img_filter(
    img: Image,
    radius: int = 100,
    center: tuple = None,
    mouse: tuple = None,
    antialias=2,
):
    """
    应用图像变形滤镜，对图像指定区域进行变形处理。

    参数:
        img (Image): 输入的 PIL 图像对象。
        radius (int): 变形影响的半径，默认为 100。
        center (tuple): 变形中心点坐标，默认为 (130, 120)。
        mouse (tuple): 鼠标拖拽目标点坐标，默认为 (130, 50)。
        antialias (int): 抗锯齿采样倍数，默认为 2。

    返回:
        Image: 处理后的图像对象。
    """
    width, height = img.size
    new_img = img.copy()
    r = radius

    if center is None:
        center = (130, 120)
    if mouse is None:
        mouse = (130, 50)

    cx, cy = center
    mx, my = mouse

    # 获取图像通道数
    nband = len(img.getpixel((0, 0)))

    # 遍历图像中的每个像素
    for x in range(width):
        for y in range(height):
            # 如果当前点超出变形半径范围，则跳过
            if sqrt((x - cx) ** 2 + (y - cy) ** 2) > r:
                continue

            found = 0
            psum = (0,) * nband

            # 抗锯齿处理：对每个像素进行子采样
            for ai in range(antialias):
                _x = x + ai / float(antialias)
                for aj in range(antialias):
                    _y = y + aj / float(antialias)
                    u, v = warp(_x, _y, r, (cx, cy), (mx, my))
                    u = int(round(u))
                    v = int(round(v))
                    # 检查映射后的坐标是否在图像范围内
                    if not (0 <= u < width and 0 <= v < height):
                        continue
                    pt = img.getpixel((u, v))
                    psum = map(operator.add, psum, pt)
                    found += 1

            # 如果有有效采样点，则更新当前像素值
            if found > 0:
                psum = _div(list(psum), found)
                new_img.putpixel((x, y), tuple(psum))

    return new_img


def img_distort(file_path: str):
    """
    对图像进行随机变形处理，模拟图像中某个区域被拖拽的效果。

    参数:
        file_path (str or np.ndarray): 图像文件路径或图像数组。

    返回:
        np.ndarray: 处理后的图像数组。
    """
    if isinstance(file_path, str):
        if os.path.exists(file_path):
            img = io.imread(file_path)
        else:
            raise FileNotFoundError("Image file not found!")
    elif isinstance(file_path, np.ndarray):
        img = file_path
    else:
        logger.error("Input file error")
        return

    img_shape = img.shape
    img_width = img_shape[1]
    img_height = img_shape[0]

    # 随机生成变形中心点和鼠标点
    center = (
        random.randint(int(0.2 * img_width), int(0.8 * img_width)),
        random.randint(int(0.2 * img_height), int(0.8 * img_height)),
    )
    mouse = (
        random.randint(int(0.2 * img_width), int(0.8 * img_width)),
        random.randint(int(0.2 * img_height), int(0.8 * img_height)),
    )
    radius = random.randint(50, 250)

    # 将图像转换为 RGB 模式的 PIL 图像
    input_img = Image.fromarray(img).convert("RGB")

    # 应用图像变形滤镜
    res_img = img_filter(input_img, radius, center, mouse)
    res_img = np.array(res_img)

    return res_img
