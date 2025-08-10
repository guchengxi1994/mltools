# pylint: disable=C0114 W0401 W0614 W0612 W1201 W1203 W0718
import json
import os

import numpy as np

from mltools.log.logger import logger
from mltools.utils.img2xml.multi_object_process import img2xml_multiobj


def j2x_conversion(json_path: str):
    """
    将 LabelMe 格式的 JSON 标注文件转换为 LabelImg 格式的 XML 文件。

    参数:
        json_path (str): 待转换的 JSON 文件路径。

    返回值:
        无返回值。转换结果将保存为同名但扩展名为 .xml 的文件。

    功能说明:
        1. 读取指定路径的 JSON 文件；
        2. 验证 JSON 中是否包含必要的字段（如 imagePath、imageWidth 等）；
        3. 提取图像信息和标注形状信息；
        4. 将多边形标注转换为边界框（bounding box），并对边界框进行有效性检查和过滤；
        5. 调用 img2xml_multiobj 函数生成对应的 XML 文件；
        6. 记录操作日志，包括成功或失败信息。
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            json_obj = json.load(f)

        # 验证 JSON 数据中是否包含必需的字段
        required_keys = ["imagePath", "imageWidth", "imageHeight", "shapes"]
        for key in required_keys:
            if key not in json_obj:
                raise KeyError(f"Missing required key in JSON: {key}")

        tmp_path = json_path.replace(".json", ".xml")
        target_path = tmp_path
        folder = os.path.dirname(os.path.abspath(json_path))

        filename = json_obj["imagePath"]
        path = tmp_path

        width = json_obj["imageWidth"]
        height = json_obj["imageHeight"]

        objs = []

        shapes = json_obj["shapes"]
        for shape in shapes:
            label = shape["label"]
            points = shape["points"]
            points_array = np.array(points)

            obj = dict()
            obj["name"] = label
            obj["difficult"] = 0
            bndbox = dict()

            xmin = np.min(points_array[:, 0])
            xmax = np.max(points_array[:, 0])
            ymin = np.min(points_array[:, 1])
            ymax = np.max(points_array[:, 1])

            # 对边界框坐标进行裁剪，确保其在图像范围内且不小于1
            bndbox["xmin"] = max(1, min(xmin, width))
            bndbox["xmax"] = max(1, min(xmax, width))
            bndbox["ymin"] = max(1, min(ymin, height))
            bndbox["ymax"] = max(1, min(ymax, height))

            obj["bndbox"] = bndbox

            # 过滤掉尺寸过小的边界框（宽高均小于10像素）
            if (
                bndbox["ymax"] - bndbox["ymin"] >= 10
                and bndbox["xmax"] - bndbox["xmin"] >= 10
            ):
                objs.append(obj)

        # 调用函数生成 XML 文件
        img2xml_multiobj(
            tmp_path, target_path, folder, filename, path, width, height, objs
        )
        logger.info(f"Done! Check {tmp_path}")

    except FileNotFoundError:
        logger.error(f"File not found: {json_path}")
    except json.JSONDecodeError:
        logger.error(f"Invalid JSON format in file: {json_path}")
    except KeyError as e:
        logger.error(f"Missing key in JSON data: {e}")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
