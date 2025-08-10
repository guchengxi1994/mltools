"""
Descripttion:
version:
Author: xiaoshuyui
email: guchengxi1994@qq.com
Date: 2022-06-12 13:29:45
LastEditors: xiaoshuyui
LastEditTime: 2022-06-12 18:11:18
"""

# image augmentation libaray
from enum import Enum
from typing import TypeVar

from numpy import ndarray

from mltools import __version__


# enum
class AugmentationTypes(Enum):
    """
    数据增强类型枚举类

    用于定义不同的数据增强模式，支持目标识别、目标分割和仅图像增强三种类型

    枚举值说明：
        RECT = 1: LabelImg格式的目标识别增强模式，使用矩形框标注
        POLYGON = 2: Labelme格式的目标分割增强模式，使用多边形标注
        IMAGE_ONLY = 3: 仅增强图像，不处理标注文件的模式
    """

    RECT = 1
    POLYGON = 2
    IMAGE_ONLY = 3


NullableNdArray = TypeVar("NullableNdArray", None, ndarray)
PathOrNdarray = TypeVar("PathOrNdarray", str, ndarray)
