# pylint: disable=C0114 W0401 W0614 W0612 W1201 W1203 W0718
import glob
import os
import xml.etree.ElementTree as ET

import numpy as np
import yaml
from skimage import io
from tqdm import tqdm

from mltools.log.logger import logger
from mltools.utils.xml2yolo.xml2yolo import read_labels


def yaml2dict(filepath):
    """
    将YAML文件转换为Python字典

    参数:
        filepath (str): YAML文件的路径

    返回:
        dict: 从YAML文件加载的数据字典

    异常:
        FileNotFoundError: 当指定的文件不存在时抛出
    """
    # 检查文件是否存在
    if not os.path.exists(filepath):
        raise FileNotFoundError("file not found")

    # 读取YAML文件并转换为字典
    with open(filepath, "r", encoding="utf-8") as f:
        y = yaml.load(f, Loader=yaml.FullLoader)
    return y


def labels2yaml(labels: list, save_path="", savefile=True):
    """
    将标签列表转换为YAML格式的标签映射文件

    该函数将输入的标签列表转换为包含标签名称和对应ID的字典映射，
    并可选择保存为YAML文件。背景标签"_background_"会被自动添加
    并映射为ID 0，其他标签从ID 1开始递增分配。

    参数:
        labels (list): 标签名称列表
        save_path (str): 保存YAML文件的路径，默认为空字符串
        savefile (bool): 是否保存为文件，默认为True

    返回:
        dict: 包含"label_names"键的字典，其值为标签名称到ID的映射字典
    """
    # 确保背景标签存在
    if "_background_" not in labels:
        labels.append("_background_")

    # 构建标签映射字典
    label_dict = {"_background_": 0}
    class_id = 1
    for label in labels:
        cleaned_label = label.strip()
        if cleaned_label != "_background_":
            label_dict[cleaned_label] = class_id
            class_id += 1

    data = {"label_names": label_dict}

    # 保存为YAML文件
    if savefile:
        try:
            file_path = os.path.join(save_path, "info.yaml")
            with open(file_path, "w", encoding="utf-8") as f:
                yaml.dump(data, f, allow_unicode=True)
            logger.info("successfully convert labels to yaml, see {}".format(file_path))
        except (IOError, OSError) as e:
            logger.error(e)

    return data


def generate_mask(xml_path, parent_path="", label_masks=None, flag=True):
    """
    根据XML标注文件生成对应的掩码图像（mask），每个目标类别占据一个唯一的ID值。

    参数:
        xml_path (str): XML标注文件的路径。
        parent_path (str): 用于保存生成mask图像的父目录路径。若为空字符串，则默认为xml_path所在目录。
        label_masks (dict): 可选的类别名称到ID映射字典。若为None，则会初始化一个新的映射。
        flag (bool): 是否将生成的mask图像保存到磁盘。若为True则保存，否则仅返回数据。

    返回:
        tuple or dict: 如果flag为True，返回(label_masks, mask_path)，其中mask_path是保存的mask图像路径；
                      否则只返回更新后的label_masks字典。
    """
    if parent_path == "":
        parent_path = os.path.dirname(xml_path)
    file_name = os.path.basename(xml_path).replace(".xml", "")
    mask_dir = os.path.join(parent_path, "mask_")

    with open(xml_path, encoding="utf-8") as in_file:
        tree = ET.parse(in_file)
    root = tree.getroot()
    size = root.find("size")
    width = int(size.find("width").text)
    height = int(size.find("height").text)

    # 初始化一个全零掩码图像，数据类型为uint8
    mask_img = np.zeros((height, width), dtype=np.uint8)

    # 初始化类别映射表
    if label_masks is None:
        label_masks = dict()
        generate_class = {"_background_": 0}
        label_masks["label_names"] = generate_class
    else:
        generate_class = label_masks["label_names"]

    # 遍历XML中的每个object标签，提取边界框并绘制到mask图像上
    for obj in root.iter("object"):
        try:
            difficult = obj.find("difficult").text
            class_name = obj.find("name").text
            xml_box = obj.find("bndbox")

            x_min = int(xml_box.find("xmin").text)
            x_max = int(xml_box.find("xmax").text)
            y_min = int(xml_box.find("ymin").text)
            y_max = int(xml_box.find("ymax").text)

            # 确保坐标顺序正确（左上到右下）
            x_min, x_max = sorted([x_min, x_max])
            y_min, y_max = sorted([y_min, y_max])

            class_id = generate_class.get(class_name)

            # 若该类别已存在，使用已有ID；否则分配新ID
            if class_id is not None:
                mask_img[y_min:y_max, x_min:x_max] = class_id
            else:
                class_id = max(generate_class.values()) + 1
                mask_img[y_min:y_max, x_min:x_max] = class_id
                generate_class[class_name] = class_id
                label_masks["label_names"] = generate_class

        except Exception as e:
            logger.error(f"Error processing object: {e}")

    # 根据flag决定是否保存mask图像
    if flag:
        os.makedirs(mask_dir, exist_ok=True)
        mask_path = os.path.join(mask_dir, f"{file_name}.jpg")
        io.imsave(mask_path, mask_img)
        print(f"process finished. see {mask_path}")
        return label_masks, mask_path
    else:
        return label_masks


def x2m_convert(xmlpath, labelPath="", yamlPath=""):
    """this function is used to convert xml to masks"""
    flagY = True
    flagL = True
    if not os.path.exists(yamlPath):
        logger.info("yaml file not exists!")
        flagY = False
        if not os.path.exists(labelPath):
            logger.info("label file not exists!")
            flagL = False
        else:
            labels = read_labels(labelPath)
            label_masks = labels2yaml(labels, savefile=False)
    else:
        label_masks = yaml2dict(yamlPath)

    parent_path = os.path.dirname(xmlpath)
    if not os.path.exists(xmlpath):
        raise FileNotFoundError("file not found")
    else:
        if os.path.isfile(xmlpath):
            logger.info("single file found")

            if flagY or flagL:
                label_masks, maskPath = generate_mask(xmlpath, parent_path, label_masks)
            else:
                label_masks, maskPath = generate_mask(xmlpath, parent_path)
            print("Done!")

            return label_masks, maskPath

        else:
            xmls = glob.glob(xmlpath + os.sep + "*.xml")
            if not os.path.exists(parent_path + os.sep + "masks_"):
                os.mkdir(parent_path + os.sep + "masks_")
            logger.info("exists {} xml files".format(len(xmls)))

            for xml in tqdm(xmls):
                if flagY or flagL:
                    label_masks = generate_mask(xml, parent_path, label_masks)
                else:
                    label_masks = generate_mask(xml, parent_path)

            print("Done!")
            print("see here {}".format(parent_path + os.sep + "masks_"))

            return label_masks, parent_path + os.sep + "masks_"
