# pylint: disable=C0114 W0401 W0614 W0612 W1201 W1203 W0718
import base64
import io
import json
import os
import traceback
import xml.etree.ElementTree as ET

import numpy as np

from mltools.log.logger import logger
from mltools.utils.json2mask.third_party import img_arr_to_b64


def img_encode(img_or_path):
    """
    将图像数据编码为base64字符串

    参数:
        img_or_path: 可以是numpy数组格式的图像数据、图像文件路径字符串、或已打开的文件对象

    返回值:
        str: base64编码的图像数据字符串

    异常:
        TypeError: 当输入参数类型不支持时抛出
    """
    # 如果输入是numpy数组，直接转换为base64编码
    if isinstance(img_or_path, np.ndarray):
        return img_arr_to_b64(img_or_path)

    # 处理文件路径或文件对象的情况
    if isinstance(img_or_path, str):
        # 读取图像文件并进行base64编码
        with open(img_or_path, "rb") as i:
            base64_data = base64.b64encode(i.read())
    elif isinstance(img_or_path, io.BufferedReader):
        # 对已打开的文件对象进行base64编码
        base64_data = base64.b64encode(img_or_path.read())
    else:
        # 输入类型不支持时抛出异常
        raise TypeError("Input type error!")

    # 将bytes类型的base64数据转换为字符串并返回
    return base64_data.decode()


def x2j_convert(xmlpath, ori_img_path, save_file=True):
    """this function is used to convert xml files (labelimg) to jsons (labelme)"""
    if not os.path.exists(xmlpath):
        logger.error(f"XML file does not exist: {xmlpath}")
        return

    if not os.path.exists(ori_img_path):
        logger.error(f"Image file does not exist: {ori_img_path}")
        return

    base64_code = img_encode(ori_img_path)
    shapes = get_polygon(xmlpath)

    father_path, filename_ext = os.path.split(ori_img_path)
    filename, _ = os.path.splitext(filename_ext)

    image_data = base64_code
    flags = {}
    version = "0.0.0"
    image_path = filename_ext

    try:
        img = io.imread(ori_img_path)
        image_height, image_width = img.shape[:2]
    except Exception as e:
        logger.error(f"Failed to read image: {e}")
        return

    result = {
        "imageData": image_data,
        "flags": flags,
        "version": version,
        "imagePath": image_path,
        "imageHeight": image_height,
        "imageWidth": image_width,
        "shapes": shapes,
    }

    if save_file:
        output_path = os.path.join(father_path, filename + ".json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, sort_keys=True, indent=4)
        logger.info(f"save to path {output_path}")
        return output_path
    else:
        return json.dumps(result, sort_keys=True, indent=4)


def x2j_convert_pascal(xmlpath, ori_img_path, save_file=True):
    """
    将Pascal VOC格式的XML标注文件转换为JSON格式标注文件。

    参数:
        xmlpath (str): Pascal VOC格式的XML标注文件路径。
        ori_img_path (str): 对应的原始图像文件路径。
        save_file (bool): 是否将转换结果保存为JSON文件，默认为True。

    返回:
        str 或 None: 如果save_file为False，返回序列化后的JSON字符串；
                     如果save_file为True且保存成功，返回保存的文件路径；
                     转换失败或出现异常时返回None。
    """
    if not os.path.exists(xmlpath) or not os.path.exists(ori_img_path):
        logger.error(f"File not exist: {xmlpath} or {ori_img_path}")
        return

    # 对图像进行Base64编码，并从XML中提取多边形标注信息
    base64_code = img_encode(ori_img_path)
    shapes = get_polygon_pascal(xmlpath)

    # 提取图像文件名（不含扩展名）和所在目录
    father_path, filename_ext = os.path.split(ori_img_path)
    filename, _ = os.path.splitext(filename_ext)

    # 构建JSON对象的基本结构
    ob = dict()
    ob["imageData"] = base64_code
    ob["flags"] = {}
    ob["version"] = "0.0.0"
    ob["imagePath"] = filename_ext

    # 获取图像尺寸信息
    try:
        img = io.imread(ori_img_path)
        img_shape = img.shape
        del img
        ob["imageHeight"] = img_shape[0]
        ob["imageWidth"] = img_shape[1]
    except Exception as e:
        logger.error(f"Failed to read image {ori_img_path}: {e}")
        return

    # 添加标注形状信息
    ob["shapes"] = shapes

    # 设置输出JSON文件路径
    output_path = os.path.join(father_path, f"{filename}_p.json")

    # 根据save_file参数决定是保存到文件还是返回JSON字符串
    if save_file:
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                j = json.dumps(ob, sort_keys=True, indent=4)
                f.write(j)
            logger.info(f"Save to path {output_path}")
            return output_path
        except Exception as e:
            logger.error(f"Failed to save JSON to {output_path}: {e}")
            return
    else:
        try:
            return json.dumps(ob, sort_keys=True, indent=4)
        except Exception as e:
            logger.error(f"Failed to serialize JSON: {e}")
            return


def get_img_shape(xml_path):
    """
    从XML文件中解析图像的宽度和高度信息

    参数:
        xml_path (str): XML文件的路径，该文件应包含图像尺寸信息

    返回:
        tuple: 包含两个元素的元组 (imgwidth, imgheight)，分别表示图像的宽度和高度字符串

    异常:
        FileNotFoundError: 当指定的XML文件不存在时抛出
        ValueError: 当XML格式无效或缺少必要的size/width/height元素时抛出
        RuntimeError: 当处理XML文件时发生其他未知错误时抛出
    """
    try:
        # 解析XML文件并获取根节点
        with open(xml_path, encoding="utf-8") as in_file:
            tree = ET.parse(in_file)
            root = tree.getroot()

            # 查找并验证size元素
            imgsize = root.find("size")
            if imgsize is None:
                raise ValueError("Missing 'size' element in XML")

            # 查找并验证width和height元素
            width_element = imgsize.find("width")
            height_element = imgsize.find("height")

            if width_element is None or height_element is None:
                raise ValueError("Missing 'width' or 'height' element in XML")

            # 提取宽度和高度的文本值
            imgwidth = width_element.text
            imgheight = height_element.text

            return imgwidth, imgheight
    except FileNotFoundError:
        raise FileNotFoundError(f"XML file not found: {xml_path}")
    except ET.ParseError as e:
        raise ValueError(f"Invalid XML format in file: {xml_path}") from e
    except Exception as e:
        raise RuntimeError(f"Error processing XML file {xml_path}: {str(e)}") from e


def get_polygon(xml_path):
    """
    从XML文件中解析多边形标注信息

    参数:
        xml_path (str): 包含多边形标注信息的XML文件路径

    返回:
        list: 包含多个形状字典的列表，每个字典包含以下键值对：
            - "flags": 标志字典（空字典）
            - "group_id": 组ID（字符串"null"）
            - "shape_type": 形状类型（字符串"polygon"）
            - "points": 多边形顶点坐标列表
            - "label": 标签名称

    异常:
        Exception: 解析XML文件时发生的任何异常都会被记录并重新抛出
    """
    shapes = []

    try:
        # 解析XML文件并获取根节点
        with open(xml_path, encoding="utf-8") as in_file:
            tree = ET.parse(in_file)
            root = tree.getroot()

            # 遍历所有object节点，提取多边形信息
            for obj in root.iter("object"):
                label = obj.find("name").text
                polygon = obj.find("polygon")

                # 跳过多边形节点不存在或顶点数少于等于2的情况
                if polygon is None or len(polygon) <= 2:
                    continue

                # 解析多边形的所有顶点坐标
                points = []
                for point_elem in polygon:
                    coords = point_elem.text.split(",")
                    point = [int(coords[0]), int(coords[1])]
                    points.append(point)

                # 构造形状字典并添加到结果列表中
                shape = {
                    "flags": {},
                    "group_id": "null",
                    "shape_type": "polygon",
                    "points": points,
                    "label": label,
                }
                shapes.append(shape)

        return shapes

    except Exception:
        logger.error(traceback.format_exc())
        raise  # Re-raise the exception after logging


def get_polygon_pascal(xml_path):
    """
    从Pascal VOC格式的XML文件中解析对象边界框信息，并以polygon格式返回

    参数:
        xml_path (str): Pascal VOC格式XML文件的路径

    返回:
        list: 包含所有对象信息的字典列表，每个字典包含以下键值：
            - flags: 标志字典（默认为空）
            - group_id: 组ID（默认为"null"）
            - shape_type: 形状类型（固定为"polygon"）
            - points: 多边形顶点坐标列表
            - label: 对象标签名称
        如果解析过程中出现异常，则返回空列表
    """
    shapes = []
    try:
        with open(xml_path, encoding="utf-8") as in_file:
            tree = ET.parse(in_file)
        root = tree.getroot()

        # 遍历XML文件中的所有object节点
        for obj in root.iter("object"):
            flags = {}
            group_id = "null"
            shape_type = "polygon"

            # 提取对象标签名称
            label_elem = obj.find("name")
            if label_elem is None or label_elem.text is None:
                logger.warning("Missing or invalid label in object")
                continue
            label = label_elem.text

            # 提取边界框信息
            bndbox = obj.find("bndbox")
            if bndbox is None:
                logger.warning("Missing bndbox in object")
                continue

            # 解析边界框坐标
            try:
                xmin = int(bndbox.find("xmin").text)
                ymin = int(bndbox.find("ymin").text)
                xmax = int(bndbox.find("xmax").text)
                ymax = int(bndbox.find("ymax").text)
            except (AttributeError, ValueError) as e:
                logger.error(f"Invalid bndbox data: {e}")
                continue

            # 将矩形边界框转换为多边形顶点（按顺时针方向）
            p1 = [xmin, ymin]
            p2 = [xmax, ymax]
            p3 = [xmin, ymax]
            p4 = [xmax, ymin]
            points = [p1, p2, p3, p4]

            # 构造对象信息字典并添加到结果列表
            dic = {
                "flags": flags,
                "group_id": group_id,
                "shape_type": shape_type,
                "points": points,
                "label": label,
            }
            shapes.append(dic)

        return shapes
    except Exception:
        logger.error("=====    Exception     =====")
        traceback.print_exc()
        return []  # Ensure consistent return on failure
