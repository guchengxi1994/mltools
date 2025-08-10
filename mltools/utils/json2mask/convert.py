# pylint: disable=C0114 W0401 W0614 W0612 W1201 W1203 W0718
import json
import os
import traceback

import yaml

from mltools.log.logger import logger
from mltools.utils.json2mask.third_party import *
from mltools.utils.json2mask.third_party_draw import *


def convert_json_to_mask(json_path: str, save_file: bool = True):
    """
    将LabelMe标注的JSON文件转换为图像掩码（mask）并可选择保存。

    该函数读取LabelMe格式的标注文件，提取图像数据和形状信息，生成对应的标签图像（mask），
    并可选择将mask图像、可视化结果以及标签名称等信息保存到指定目录中。

    参数:
        json_path (str): LabelMe标注文件的路径，应为一个.json文件。
        save_file (bool, optional): 是否将生成的mask及相关文件保存到磁盘。默认为True。

    返回:
        如果save_file为False，则返回生成的标签图像数组（numpy.ndarray）；
        如果save_file为True，则无返回值（None）。

    异常:
        如果在处理过程中发生异常，会记录错误日志并重新抛出异常。
    """
    parent_path = os.path.dirname(json_path) + os.sep
    try:
        # 读取LabelMe的JSON标注文件
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)

        # 解码base64编码的图像数据
        img = img_b64_to_arr(data["imageData"])

        # 将shapes转换为标签图像和标签名称列表
        lbl, lbl_names = labelme_shapes_to_label(img.shape, data["shapes"])

        # 构造每个标签的描述文本，用于可视化显示
        captions = [f"{l}: {name}" for l, name in enumerate(lbl_names)]

        # 绘制带标签名称的可视化图像
        lbl_viz = draw_label(lbl, img, captions)

        # 将非零标签值统一设为255，便于二值化显示
        lbl[lbl > 0] = 255

        # 转换标签图像的数据类型为uint8
        lbl = np.array(lbl, dtype=np.uint8)

        if save_file:
            # 构造保存路径和文件名
            out_dir = os.path.basename(json_path).split(".json")[0]
            save_file_name = out_dir
            maskdir = os.path.join(parent_path, "mask")
            maskvizdir = os.path.join(parent_path, "mask_viz")

            # 创建保存目录（如果不存在）
            os.makedirs(maskdir, exist_ok=True)
            os.makedirs(maskvizdir, exist_ok=True)

            # 保存标签图像和可视化图像
            PIL.Image.fromarray(lbl).save(
                os.path.join(maskdir, save_file_name + ".png")
            )
            PIL.Image.fromarray(lbl_viz).save(
                os.path.join(maskvizdir, save_file_name + "_label_viz.png")
            )

            # 保存标签名称到文本文件
            with open(
                os.path.join(maskdir, "label_names.txt"), "w", encoding="utf-8"
            ) as f:
                for lbl_name in lbl_names:
                    f.write(lbl_name + "\n")

            # 保存标签信息到yaml文件
            info = dict(label_names=lbl_names)
            with open(os.path.join(maskdir, "info.yaml"), "w", encoding="utf-8") as f:
                yaml.safe_dump(info, f, default_flow_style=False)

            logger.info(f"Saved to: {maskdir}")

        else:
            # 如果不保存文件，则返回生成的标签图像
            return lbl

    except Exception:
        logger.error("=====    Exception     =====")
        traceback.print_exc()
        return None
