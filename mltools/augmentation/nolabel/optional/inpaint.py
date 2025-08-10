import numpy as np
from skimage.restoration import inpaint

from mltools.utils.generate_polygon import generate_polygon, generate_rectangle


def rectangle_inpaint(img: np.ndarray, start_point: tuple = None):
    """
    对图像中的矩形区域进行修复处理
    
    参数:
        img: 输入的图像数组，格式为numpy ndarray
        start_point: 矩形区域的起始点坐标，默认为None
    
    返回:
        修复后的图像数组，数据类型为uint8
    """
    # 获取图像形状并生成矩形掩码
    img_shape = img.shape
    mask = np.array(generate_rectangle(img_shape, start_point) / 255, dtype=bool)

    # 使用双调和插值方法进行图像修复
    result = inpaint.inpaint_biharmonic(
        img,
        mask,
    )
    # 将结果转换为0-255的uint8格式
    return np.array(result * 255, dtype=np.uint8)


def polygon_inpaint(img: np.ndarray, start_point: tuple = None):
    """
    对图像中的多边形区域进行修复处理
    
    参数:
        img: 输入的图像数组，格式为numpy ndarray
        start_point: 多边形区域的起始点坐标，默认为None
    
    返回:
        修复后的图像数组，数据类型为uint8
    """
    # 获取图像形状并生成多边形掩码
    img_shape = img.shape
    mask = generate_polygon(img_shape, start_point)

    # 使用双调和插值方法进行图像修复
    result = inpaint.inpaint_biharmonic(
        img,
        mask,
    )
    # 将结果转换为0-255的uint8格式
    return np.array(result * 255, dtype=np.uint8)
