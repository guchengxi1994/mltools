# pylint: disable=C0114
import os
import xml.etree.ElementTree as ET
from xml.dom.minidom import parse

import xmltodict


def json_to_xml(json_str):
    """
    将JSON字符串转换为XML字符串

    参数:
        json_str (str): 需要转换的JSON字符串

    返回值:
        str: 转换后的XML字符串
    """
    # 使用xmltodict库的unparse()方法将json转换为xml
    # 参数pretty=1用于格式化输出xml，使其具有良好的可读性
    xml_str = xmltodict.unparse(json_str, pretty=1)
    return xml_str


def img2xml(
    folder: str,
    filename: str,
    path: str,
    width: int,
    height: int,
    name: str,
    xmin: int,
    ymin: int,
    xmax: int,
    ymax: int,
):
    """
    将图像信息和标注信息转换为XML格式

    参数:
        folder (str): 图像文件所在的文件夹名称
        filename (str): 图像文件名
        path (str): 图像文件的完整路径
        width (int): 图像宽度
        height (int): 图像高度
        name (str): 标注对象的名称
        xmin (int): 标注框左上角x坐标
        ymin (int): 标注框左上角y坐标
        xmax (int): 标注框右下角x坐标
        ymax (int): 标注框右下角y坐标

    返回:
        XML格式的标注数据
    """

    # 创建基础标注信息
    annotation = {}
    annotation["folder"] = folder
    annotation["filename"] = filename
    annotation["path"] = path

    # 设置数据源信息
    source = {}
    source["database"] = "Unknown"

    annotation["source"] = source

    # 设置图像尺寸信息
    size = {}
    size["width"] = width
    size["height"] = height
    size["depth"] = 1

    annotation["size"] = size

    annotation["segmented"] = 0

    # 创建标注对象信息
    obj = {}
    obj["name"] = name
    obj["difficult"] = 0

    # 设置标注框坐标信息
    bndbox = {}

    bndbox["xmin"] = xmin
    bndbox["ymin"] = ymin
    bndbox["xmax"] = xmax
    bndbox["ymax"] = ymax

    obj["bndbox"] = bndbox

    annotation["object"] = obj
    dicts = {"annotation": annotation}

    return json_to_xml(dicts)


def write_xml(dom_tree_path, target_path, name: str, bndbox: dict):
    """
    将目标检测的标注信息写入XML文件中，生成符合Pascal VOC格式的XML标签文件。

    参数:
        dom_tree_path (str): 原始XML模板文件路径，用于读取基础DOM结构。
        target_path (str): 目标输出XML文件路径，用于保存更新后的标注信息。
        name (str): 检测对象的类别名称。
        bndbox (dict): 包含边界框坐标的字典，键为 "xmin", "ymin", "xmax", "ymax"。

    返回值:
        无返回值。函数执行后会在指定路径生成或更新XML文件。
    """
    if os.path.exists(dom_tree_path):
        dom_tree = parse(dom_tree_path)
        # print(domTree)
        root_node = dom_tree.documentElement
        customer_node = dom_tree.createElement("object")

        # 创建并添加 <name> 节点
        name_node = dom_tree.createElement("name")
        name_text_value = dom_tree.createTextNode(name)
        name_node.appendChild(name_text_value)  # 把文本节点挂到name_node节点
        customer_node.appendChild(name_node)

        # 创建并添加 <difficult> 节点，默认值为0
        phone_node = dom_tree.createElement("difficult")
        phone_text_value = dom_tree.createTextNode(str(0))
        phone_node.appendChild(phone_text_value)  # 把文本节点挂到name_node节点
        customer_node.appendChild(phone_node)

        # 创建并添加 <bndbox> 节点及其子节点 xmin, ymin, xmax, ymax
        comments_node = dom_tree.createElement("bndbox")
        xmin = dom_tree.createElement("xmin")
        ymin = dom_tree.createElement("ymin")
        xmax = dom_tree.createElement("xmax")
        ymax = dom_tree.createElement("ymax")
        # root = {}
        # root['bndbox'] = bndbox
        # s = '<?xml version="1.0" encoding="utf-8"?>'
        xmin_text = dom_tree.createTextNode(str(bndbox["xmin"]))
        ymin_text = dom_tree.createTextNode(str(bndbox["ymin"]))
        xmax_text = dom_tree.createTextNode(str(bndbox["xmax"]))
        ymax_text = dom_tree.createTextNode(str(bndbox["ymax"]))

        xmin.appendChild(xmin_text)
        ymin.appendChild(ymin_text)
        xmax.appendChild(xmax_text)
        ymax.appendChild(ymax_text)

        comments_node.appendChild(xmin)
        comments_node.appendChild(ymin)
        comments_node.appendChild(xmax)
        comments_node.appendChild(ymax)
        customer_node.appendChild(comments_node)

        # 将新创建的<object>节点添加到根节点下
        root_node.appendChild(customer_node)
        with open(target_path, "w", encoding="utf-8") as f:
            dom_tree.writexml(f, addindent="  ", encoding="utf-8")


def pretty_xml(element, indent, newline, level=0):
    """
    格式化XML元素，使其具有良好的缩进和换行格式

    Args:
        element: Element对象，需要格式化的XML元素
        indent: str，用于缩进的字符串，通常为空格或制表符
        newline: str，换行符
        level: int，当前元素的层级深度，默认为0

    Returns:
        Element: 格式化后的XML元素
    """

    # 处理当前元素的文本内容格式化
    if element is not None:  # 判断element是否有子元素
        if element.text is None or element.text.isspace():  # 如果element的text没有内容
            element.text = newline + indent * (level + 1)
        else:
            element.text = (
                newline
                + indent * (level + 1)
                + element.text.strip()
                + newline
                + indent * (level + 1)
            )
    # else:  # 此处两行如果把注释去掉，Element的text也会另起一行
    # element.text = newline + indent * (level + 1) + element.text.strip() + newline + indent * level

    # 处理子元素的格式化
    temp = list(element)  # 将elemnt转成list
    for subelement in temp:
        # 根据子元素在列表中的位置设置不同的缩进格式
        if temp.index(subelement) < (
            len(temp) - 1
        ):  # 如果不是list的最后一个元素，说明下一个行是同级别元素的起始，缩进应一致
            subelement.tail = newline + indent * (level + 1)
        else:  # 如果是list的最后一个元素， 说明下一行是母元素的结束，缩进应该少一个
            subelement.tail = newline + indent * level
        pretty_xml(subelement, indent, newline, level=level + 1)  # 对子元素进行递归操作
    return element


def img2xml_multiobj(
    tmp_path: str,
    target_path: str,
    folder: str,
    filename: str,
    path: str,
    width: int,
    height: int,
    objs: list,
):
    """
    将图像信息和多个目标对象的标注信息转换为XML格式并写入文件。

    参数:
        tmp_path (str): 临时XML文件的保存路径。
        target_path (str): 最终XML文件的保存路径。
        folder (str): 图像所在的文件夹名称。
        filename (str): 图像文件名。
        path (str): 图像的完整路径。
        width (int): 图像的宽度。
        height (int): 图像的高度。
        objs (list): 包含多个目标对象信息的列表，每个对象是一个字典，格式如下：
            [{'name': 'object_name', 'difficult': 0, 'bndbox': {'xmin': int, 'ymin': int, 'xmax': int, 'ymax': int}}]

    返回值:
        无返回值。函数将生成的XML内容写入指定的文件中。
    """

    # 构建基础的annotation字典结构
    annotation = {}
    annotation["folder"] = folder
    annotation["filename"] = filename
    annotation["path"] = path

    source = {}
    source["database"] = "Unknown"
    annotation["source"] = source

    size = {}
    size["width"] = width
    size["height"] = height
    size["depth"] = 1
    annotation["size"] = size

    annotation["segmented"] = 0

    # 如果存在目标对象，则处理第一个对象并写入初始XML内容
    if len(objs) > 0:
        obj = objs[0]
        bndbox = obj["bndbox"]

        with open(tmp_path, "w", encoding="utf-8") as f:
            f.writelines(
                img2xml(
                    folder,
                    filename,
                    path,
                    width,
                    height,
                    obj["name"],
                    bndbox["xmin"],
                    bndbox["ymin"],
                    bndbox["xmax"],
                    bndbox["ymax"],
                )
            )

        # 如果有多个对象，则依次处理其余对象并追加到XML中
        if len(objs) > 1:
            for i in range(1, len(objs)):
                o = objs[i]
                bn = o["bndbox"]
                bndbox = {}

                bndbox["xmin"] = bn["xmin"]
                bndbox["ymin"] = bn["ymin"]
                bndbox["xmax"] = bn["xmax"]
                bndbox["ymax"] = bn["ymax"]

                write_xml(tmp_path, target_path, o["name"], bndbox)

        # 解析临时XML文件，美化格式后重新写入
        dom_tree = ET.parse(tmp_path)
        root = dom_tree.getroot()
        root = pretty_xml(root, " ", "\n")
        tree = ET.ElementTree(root)
        tree.write(tmp_path, encoding="utf-8")
