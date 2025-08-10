import random

import numpy as np
from skimage.transform import resize


def cutmix(img1: np.ndarray, img2: np.ndarray, factor: float = 0.5):
    """
    对两张图像应用CutMix数据增强方法。该方法从第二张图像中随机裁剪一个矩形区域，
    并将其粘贴到第一张图像的对应位置，其余区域保持第一张图像不变。

    参数:
        img1 (np.ndarray): 第一张输入图像，作为基础图像。
        img2 (np.ndarray): 第二张输入图像，用于提取矩形区域。
        factor (float): 控制裁剪区域大小的比例因子，默认值为0.5。

    返回:
        np.ndarray: 应用CutMix后的合成图像，数据类型为uint8。

    异常:
        ValueError: 当输入不是numpy数组或图像维度不足时抛出。
    """

    # 输入验证：确保输入是numpy数组且具有足够的维度
    if not isinstance(img1, np.ndarray) or not isinstance(img2, np.ndarray):
        raise ValueError("Inputs must be numpy arrays.")
    if img1.ndim < 2 or img2.ndim < 2:
        raise ValueError("Input images must have at least two dimensions.")

    img_shape_1 = img1.shape
    img2 = resize(img2, (img_shape_1[1], img_shape_1[0]), preserve_range=True)

    h, w = img_shape_1[0], img_shape_1[1]

    # 随机生成矩形区域的起始点（左上角），确保不会越界
    start_x = random.randint(0, max(0, int(0.5 * h) - 1))
    start_y = random.randint(0, max(0, int(0.5 * w) - 1))

    # 随机生成矩形区域的高度和宽度
    rect_height = random.randint(0, max(1, int(factor * h)))
    rect_width = random.randint(0, max(1, int(factor * w)))

    # 确保矩形区域不会超出图像边界
    end_x = min(start_x + rect_height, h)
    end_y = min(start_y + rect_width, w)

    # 应用CutMix：将img1中的矩形区域置零
    img1_copy = img1.copy()
    img1_copy[start_x:end_x, start_y:end_y] = 0

    # 提取img2中对应的矩形区域并构造掩码图像
    img2_masked = np.zeros_like(img2)
    img2_masked[start_x:end_x, start_y:end_y] = img2[start_x:end_x, start_y:end_y]

    # 合成图像并安全转换为uint8类型
    combined = np.clip(
        img1_copy.astype(np.float32) + img2_masked.astype(np.float32), 0, 255
    )
    return combined.astype(np.uint8)
