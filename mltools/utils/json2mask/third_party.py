""" codes are from `labelme`
    incase `labelme` is not installed
"""

import base64
import io
import math
import uuid

import numpy as np
import PIL.Image
import PIL.ImageDraw

from mltools.decorators.third_party import ThirdPartyFeature


@ThirdPartyFeature("labelme", False)
def img_b64_to_arr(img_b64):
    """
    将base64编码的图片数据转换为数组格式

    参数:
        img_b64 (str): base64编码的图片数据字符串

    返回:
        img_arr: 图片数据的数组表示形式
    """
    # 解码base64图片数据
    img_data = base64.b64decode(img_b64)
    # 将解码后的图片数据转换为数组格式
    img_arr = img_data_to_arr(img_data)
    return img_arr


@ThirdPartyFeature("labelme", False)
def img_data_to_arr(img_data):
    """
    将图像数据转换为numpy数组格式

    参数:
        img_data: 图像数据，通常为字节流或文件路径等格式

    返回:
        numpy.ndarray: 转换后的图像数组

    异常:
        可能抛出与img_data_to_pil函数相关的异常，如文件不存在、格式不支持等
    """
    # 将图像数据转换为PIL图像对象
    img_pil = img_data_to_pil(img_data)

    # 将PIL图像对象转换为numpy数组
    img_arr = np.array(img_pil)

    return img_arr


@ThirdPartyFeature("labelme", False)
def img_data_to_pil(img_data):
    """
    将图像数据转换为PIL图像对象

    参数:
        img_data (bytes): 图像的二进制数据

    返回:
        PIL.Image: 转换后的PIL图像对象
    """
    # 创建字节流对象用于存储图像数据
    f = io.BytesIO()
    f.write(img_data)
    # 使用PIL打开字节流中的图像
    img_pil = PIL.Image.open(f)
    return img_pil


@ThirdPartyFeature("labelme", False)
def img_arr_to_b64(img_arr):
    """
    将图像数组转换为base64编码的PNG格式数据

    参数:
        img_arr: numpy数组格式的图像数据

    返回值:
        bytes: base64编码的PNG图像数据
    """
    # 将numpy数组转换为PIL图像对象
    img_pil = PIL.Image.fromarray(img_arr)

    # 创建字节流缓冲区并保存PNG格式图像
    f = io.BytesIO()
    img_pil.save(f, format="PNG")
    img_bin = f.getvalue()

    # 将二进制图像数据编码为base64格式
    return base64.encodebytes(img_bin)


@ThirdPartyFeature("labelme", False)
def labelme_shapes_to_label(img_shape, shapes):
    """
    将labelme格式的shapes转换为标签图像和标签值映射

    参数:
        img_shape: 图像形状，格式为(height, width)或(height, width, channels)
        shapes: labelme格式的shapes列表，每个shape包含"label"等信息

    返回:
        tuple: (lbl, label_name_to_value)
            lbl: 标签图像数组，每个像素值对应相应的标签值
            label_name_to_value: 标签名称到标签值的映射字典
    """
    # 初始化标签名称到标签值的映射，背景标签值为0
    label_name_to_value = {"_background_": 0}

    # 遍历所有shapes，为每个唯一的标签名称分配一个递增的标签值
    for shape in shapes:
        label_name = shape["label"]
        if label_name in label_name_to_value:
            label_value = label_name_to_value[label_name]
        else:
            # 为新标签名称分配新的标签值
            label_value = len(label_name_to_value)
            label_name_to_value[label_name] = label_value

    # 调用shapes_to_label函数生成标签图像
    lbl, _ = shapes_to_label(img_shape, shapes, label_name_to_value)
    return lbl, label_name_to_value


@ThirdPartyFeature("labelme", False)
def shapes_to_label(img_shape, shapes, label_name_to_value):
    """
    将形状数据转换为分类标签和实例标签矩阵

    参数:
        img_shape: 图像形状，用于确定标签矩阵的尺寸
        shapes: 形状列表，每个形状包含点坐标、标签等信息
        label_name_to_value: 标签名称到标签值的映射字典

    返回:
        tuple: (cls, ins)
            - cls: 分类标签矩阵，每个像素点对应分类标签值
            - ins: 实例标签矩阵，每个像素点对应实例标签值
    """
    # 初始化分类标签矩阵和实例标签矩阵
    cls = np.zeros(img_shape[:2], dtype=np.int32)
    ins = np.zeros_like(cls)
    instances = {}

    # 遍历所有形状，为每个形状生成对应的标签掩码
    for shape in shapes:
        points = shape["points"]
        label = shape["label"]
        group_id = shape.get("group_id")
        if group_id is None:
            group_id = uuid.uuid4()  # Changed to uuid4 for better randomness
        shape_type = shape.get("shape_type", None)

        cls_name = label
        instance = (cls_name, group_id)

        # 为新实例分配唯一的实例ID
        if instance not in instances:
            instances[instance] = len(instances) + 1
        ins_id = instances[instance]
        cls_id = label_name_to_value[cls_name]

        # 生成形状对应的掩码，并更新分类和实例标签矩阵
        mask = shape_to_mask(img_shape[:2], points, shape_type)
        cls[mask] = cls_id
        ins[mask] = ins_id

    return cls, ins


@ThirdPartyFeature("labelme", False)
def shape_to_mask(img_shape, points, shape_type=None, line_width=10, point_size=5):
    """
    根据给定的形状类型和点坐标，在图像上绘制对应的掩码（mask）。

    参数:
        img_shape (tuple): 图像的形状，格式为 (height, width) 或 (height, width, channels)。
        points (list): 点坐标的列表，每个点是一个包含两个元素的可迭代对象 [x, y]。
        shape_type (str, optional): 形状类型。支持 "circle"、"rectangle"、"line"、"linestrip"、"point" 和多边形（默认）。
        line_width (int, optional): 绘制线段或线条时的宽度，默认为 10。
        point_size (int, optional): 绘制点时的半径大小，默认为 5。

    返回:
        numpy.ndarray: 布尔类型的二维数组，表示生成的掩码。
    """
    # 初始化一个与图像尺寸相同的全零掩码
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    mask_pil = PIL.Image.fromarray(mask)
    draw = PIL.ImageDraw.Draw(mask_pil)

    # 将点坐标转换为元组形式
    xy = [tuple(point) for point in points]

    # 根据不同的形状类型绘制相应的图形
    if shape_type == "circle":
        if len(xy) != 2:
            raise ValueError("Shape of shape_type=circle must have 2 points")
        (cx, cy), (px, py) = xy
        d = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)
        draw.ellipse([cx - d, cy - d, cx + d, cy + d], outline=1, fill=1)
    elif shape_type == "rectangle":
        if len(xy) != 2:
            raise ValueError("Shape of shape_type=rectangle must have 2 points")
        draw.rectangle(xy, outline=1, fill=1)
    elif shape_type == "line":
        if len(xy) != 2:
            raise ValueError("Shape of shape_type=line must have 2 points")
        draw.line(xy=xy, fill=1, width=line_width)
    elif shape_type == "linestrip":
        draw.line(xy=xy, fill=1, width=line_width)
    elif shape_type == "point":
        if len(xy) != 1:
            raise ValueError("Shape of shape_type=point must have 1 points")
        cx, cy = xy[0]
        r = point_size
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=1, fill=1)
    else:
        if len(xy) <= 2:
            raise ValueError("Polygon must have points more than 2")
        draw.polygon(xy=xy, outline=1, fill=1)

    # 将PIL图像转回numpy数组，并转换为布尔类型
    mask = np.array(mask_pil, dtype=bool)
    return mask
