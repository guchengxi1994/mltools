# pylint: disable=C0114 W1401
import multiprocessing
import os

from mltools.log.logger import logger

__CPUS__ = multiprocessing.cpu_count()
del multiprocessing

logger.info(
    """
    __  _____  ______            __    
   /  |/  / / /_  __/___  ____  / /____
  / /|_/ / /   / / / __ \/ __ \/ / ___/
 / /  / / /___/ / / /_/ / /_/ / (__  )
/_/  /_/_____/_/  \____/\____/_/____/
"""
)

__version__ = "0.1.2"


def split_file_name(p: str) -> str:
    """
    从文件路径中提取不带扩展名的文件名

    参数:
        p (str): 完整的文件路径字符串

    返回值:
        str: 不包含扩展名的文件名
    """
    # 提取路径中的文件名部分（去掉目录路径）
    s = os.path.split(p)[-1]
    # 去掉文件名的扩展名并返回
    return os.path.splitext(s)[0]


def exists(s: str, ls: list) -> bool:
    """
    检查字符串s是否存在于列表ls中

    参数:
        s (str): 要查找的字符串
        ls (list): 要搜索的列表

    返回值:
        bool: 如果字符串s在列表ls中存在则返回True，否则返回False
    """
    # 创建一个布尔值列表，表示s是否在ls中的每个元素里
    res = [s in ls for v in ls]
    # 检查结果列表的长度是否大于0
    return len(res) > 0
