# pylint: disable=C0114 W0401 W0614 W0612 W1201 W0718 E0611
import json
import os
import traceback

import numpy as np
import yaml
from skimage.draw import polygon as spolygon

from mltools.log.logger import logger
from mltools.utils.json2mask.third_party import *
from mltools.utils.json2mask.third_party_draw import *
from mltools.utils.labels2yaml import labels2yaml


def convert_json_to_mask_with_label(json_path, yaml_path, save_file: bool = True):
    """
    将指定的JSON标注文件转换为掩码图像，并可选择保存相关文件。

    该函数读取一个JSON格式的图像标注文件，将其转换为语义分割所需的掩码图像，
    并可以选择将掩码图像、可视化结果及相关标签信息保存到文件中。

    参数:
        json_path (str): JSON标注文件的路径。
        yaml_path (str): 包含标签映射信息的YAML配置文件路径。
        save_file (bool, optional): 是否将生成的掩码及附加信息保存到文件。默认为True。

    返回:
        numpy.ndarray or None: 如果save_file为False，则返回生成的掩码数组；否则返回None。
                               若过程中发生异常，也返回None。
    """
    parent_path = os.path.dirname(json_path) + os.sep
    try:
        # 读取JSON标注文件
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        img = img_b64_to_arr(data["imageData"])
        mask = generate_mask_file(data, yaml_path)

        if save_file:
            # 获取标签名称并生成可视化图像
            lbl_names = get_yaml_keys(yaml_path)
            captions = [f"{v}:{k}" for k, v in lbl_names.items()]
            lbl_viz = draw_label(mask, img, captions)
            out_dir = os.path.basename(json_path).split(".json")[0]
            save_file_name = out_dir

            # 创建保存目录
            masks_root = os.path.join(parent_path, "masks_")
            maskdir = os.path.join(masks_root, "mask")
            maskvizdir = os.path.join(masks_root, "mask_viz")

            os.makedirs(maskdir, exist_ok=True)
            os.makedirs(maskvizdir, exist_ok=True)

            # 保存掩码图像和可视化图像
            PIL.Image.fromarray(mask).save(
                os.path.join(maskdir, save_file_name + ".png")
            )
            PIL.Image.fromarray(lbl_viz).save(
                os.path.join(maskvizdir, save_file_name + "_label_viz.png")
            )

            # 保存标签名称列表
            with open(
                os.path.join(maskdir, "label_names.txt"), "w", encoding="utf-8"
            ) as f:
                for lbl_name in lbl_names:
                    f.write(lbl_name + "\n")

            # 保存标签信息到YAML文件
            info = dict(label_names=lbl_names)
            with open(os.path.join(maskdir, "info.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(info, f, default_flow_style=False)
            logger.info("Saved to " + masks_root)
        else:
            # 不保存文件时返回掩码副本
            res = mask.copy()
            return res
    except Exception as e:
        # 异常处理：记录错误日志并返回None
        logger.error("=====    Exception     =====")
        traceback.print_exc()
        return None


def generate_mask_file(data, yaml_file):
    """
    根据图像数据和yaml配置文件生成掩码图像文件

    参数:
        data: 包含图像信息和形状信息的字典，需要包含imageHeight、imageWidth和shapes键
        yaml_file: yaml配置文件路径，用于获取标签对应的数值

    返回:
        mask: 生成的掩码图像，numpy数组格式
    """
    h = data["imageHeight"]
    w = data["imageWidth"]
    mask = np.zeros((h, w)).astype(np.uint8)
    yaml_info = read_yaml_file(yaml_file)

    try:
        shapes = data["shapes"]
        for i in shapes:
            k = i["label"]
            v = read_yaml_file_vals(yaml_info, k)
            polygon = i["points"]
            if v != 0:
                mask = draw_mask(polygon, mask, int(v))
        return mask

    except Exception as e:
        logger.error(e)


def read_yaml_file(yaml_file):
    """
    读取YAML或TXT文件，提取标签名称列表

    参数:
        yaml_file (str or dict): 文件路径字符串(.yaml或.txt)或包含标签信息的字典

    返回:
        list or None: 成功时返回标签名称列表，失败时返回None
    """
    # 处理文件路径输入的情况
    if isinstance(yaml_file, str) and os.path.exists(yaml_file):
        # 处理YAML文件
        if yaml_file.endswith(".yaml"):
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                return data.get("label_names")
            except KeyError:
                logger.error("Missing 'label_names' key in YAML file: %s", yaml_file)
                return None
            except Exception as e:
                logger.error("Error reading YAML file %s: %s", yaml_file, str(e))
                return None

        # 处理TXT文件
        elif yaml_file.endswith(".txt"):
            try:
                with open(yaml_file, "r", encoding="utf-8") as f:
                    class_list = f.readlines()
                res = labels2yaml(class_list, savefile=False)
                return res.get("label_names")
            except Exception as e:
                logger.error("Error processing TXT file %s: %s", yaml_file, str(e))
                return None

    # 处理字典输入的情况
    elif isinstance(yaml_file, dict):
        try:
            return yaml_file["label_names"]
        except KeyError:
            logger.error("Missing 'label_names' key in input dict: %s", yaml_file)
            return None

    # 输入类型错误处理
    else:
        logger.error(
            'input type error. must be a .txt file or .yaml file or a dict like {"label_names":["classA":1,...,"classN":10]}'
        )
        return None


def read_yaml_file_vals(cls_info: dict, k: str):
    """
    从字典中读取指定键的值，如果键不存在则返回默认值0

    参数:
        cls_info (dict): 包含配置信息的字典
        k (str): 要查找的键名

    返回:
        与键k关联的值，如果键不存在则返回0
    """
    return cls_info.get(k, 0)


def draw_mask(polygon, mask: np.ndarray, val: int):
    """
    在掩码图像上绘制多边形区域，并将该区域设置为指定值

    参数:
        polygon: 多边形顶点坐标列表，每个元素为[x, y]格式的坐标点
        mask (np.ndarray): 输入的掩码图像数组
        val (int): 要设置给多边形区域的像素值

    返回:
        np.ndarray: 更新后的掩码图像，数据类型为uint8
    """
    # 将多边形坐标转换为整数类型数组
    area = np.array(polygon, dtype=np.int32)
    # 使用多边形坐标生成填充区域的行索引和列索引
    rr, cc = spolygon(area[:, 1], area[:, 0])
    # 将多边形区域内的像素值设置为指定值
    mask[rr, cc] = val
    # 将掩码转换为uint8数据类型
    mask = np.array(mask, dtype=np.uint8)
    return mask


def get_yaml_keys(yaml_file):
    """
    从YAML文件中获取标签键值

    参数:
        yaml_file (str): YAML文件路径

    返回:
        list: 标签名称列表

    异常:
        Exception: 文件读取或解析过程中可能出现的异常
    """
    try:
        # 打开并读取YAML文件内容
        with open(yaml_file, "r", encoding="utf-8") as f:
            # 根据文件扩展名选择不同的处理方式
            if yaml_file.endswith(".yaml"):
                # 使用yaml库直接解析.yaml文件
                x = yaml.safe_load(f.read())
                return x["label_names"]
            else:
                # 读取文件所有行，转换为YAML格式后解析
                lis = f.readlines()
                return labels2yaml(lis, savefile=False)["label_names"]
    except Exception as e:
        # Re-raise or handle appropriately based on your application's error handling strategy
        raise e
