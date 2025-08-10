import random
import numpy as np
import skimage
from skimage.transform import resize

from mltools.decorators.deprecated import DeprecatedFeature
from mltools.log.logger import logger

from .resize import img_resize


def get_mean_size(imgs: list):
    """
    计算图像列表中所有图像的平均高度和宽度。

    参数:
        imgs (list): 图像列表，每个元素应为具有 shape 属性的图像对象（如 numpy.ndarray）。

    返回:
        tuple: 包含两个整数，分别为平均高度和平均宽度。
    """
    heights = [img.shape[0] for img in imgs]
    widths = [img.shape[1] for img in imgs]
    return int(np.mean(heights)), int(np.mean(widths))


@DeprecatedFeature("[mosaic_img] is deprecated, use [mosaic_img_no_reshape] instead")
def mosaic_img(imgs: list, height_factor=0.5, width_factor=0.5):
    """
    将图像列表中的图像拼接成一张马赛克图像（已弃用）。

    参数:
        imgs (list): 图像列表。
        height_factor (float): 高度方向上的缩放因子。
        width_factor (float): 宽度方向上的缩放因子。

    返回:
        numpy.ndarray: 拼接后的马赛克图像。
    """
    if not isinstance(imgs, list):
        logger.error("Input must be a list!")
        return

    if not imgs:
        logger.error("No image found!")
        return

    # 补齐到 4 张
    while len(imgs) < 4:
        imgs.append(imgs[0])

    mean_height, mean_width = get_mean_size(imgs)

    def resize_and_scale(img, h_factor, w_factor):
        """
        调整图像大小并进行缩放处理。

        参数:
            img: 输入图像。
            h_factor (float): 高度缩放因子。
            w_factor (float): 宽度缩放因子。

        返回:
            调整后的图像。
        """
        resized = skimage.transform.resize(img, (mean_height, mean_width))
        scaled = (resized * 255).astype(np.uint8)
        return img_resize(np.array(scaled), h_factor, w_factor)

    img_left_top = resize_and_scale(imgs[0], height_factor, width_factor)
    img_right_top = resize_and_scale(imgs[1], height_factor, 1 - width_factor)
    img_left_bottom = resize_and_scale(imgs[2], 1 - height_factor, width_factor)
    img_right_bottom = resize_and_scale(imgs[3], 1 - height_factor, 1 - width_factor)

    # 拼接上半部分和下半部分
    top_row = np.hstack((img_left_top, img_right_top))
    bottom_row = np.hstack((img_left_bottom, img_right_bottom))

    # 垂直堆叠上下两行
    return np.vstack((top_row, bottom_row))


def mosaic_img_no_reshape(imgs: list, height_factor=0.5, width_factor=0.5):
    """
    不改变原始图像形状的情况下，将四张图像拼接为马赛克图像。

    参数:
        imgs (list): 包含四个图像的列表。
        height_factor (float): 高度方向的比例因子。
        width_factor (float): 宽度方向的比例因子。

    返回:
        tuple: 包含以下内容：
            - 拼接后的图像 (numpy.ndarray)
            - 图像排列顺序 (list)
            - 实际使用的 height_factor (float)
            - 实际使用的 width_factor (float)
    """
    assert isinstance(imgs, list) and len(imgs) == 4, \
        "input must be a list[str_or_ndarray] with length=4"

    img1, img2, img3, img4 = imgs
    img_shape1 = img1.shape

    # 保证所有图片统一大小
    img2 = resize(img2, (img_shape1[0], img_shape1[1]), preserve_range=True)
    img3 = resize(img3, (img_shape1[0], img_shape1[1]), preserve_range=True)
    img4 = resize(img4, (img_shape1[0], img_shape1[1]), preserve_range=True)

    # 保证比例 >= 0.5
    height_factor = max(height_factor, 1 - height_factor)
    width_factor = max(width_factor, 1 - width_factor)

    mask_img = np.zeros(
        (int(img_shape1[0] / height_factor), int(img_shape1[1] / width_factor), 3)
    )
    mask_shape = mask_img.shape

    # 各种排列方式
    layouts = {
        0: [(1, 0, 0), (2, 0, mask_shape[1] - img_shape1[1]),
            (3, mask_shape[0] - img_shape1[0], 0),
            (4, mask_shape[0] - img_shape1[0], mask_shape[1] - img_shape1[1])],
        1: [(1, 0, 0), (2, 0, mask_shape[1] - img_shape1[1]),
            (3, mask_shape[0] - img_shape1[0], 0),
            (4, mask_shape[0] - img_shape1[0], mask_shape[1] - img_shape1[1])],
        2: [(1, 0, 0), (2, 0, mask_shape[1] - img_shape1[1]),
            (3, mask_shape[0] - img_shape1[0], 0),
            (4, mask_shape[0] - img_shape1[0], mask_shape[1] - img_shape1[1])],
        3: [(1, 0, 0), (2, 0, mask_shape[1] - img_shape1[1]),
            (3, mask_shape[0] - img_shape1[0], 0),
            (4, mask_shape[0] - img_shape1[0], mask_shape[1] - img_shape1[1])]
    }
    # 上面写成一样只是为了示例，实际你可以直接把四种排列映射写成不同的索引和坐标

    front = random.randint(0, 3)
    order = layouts[front]

    imgs_map = {1: img1, 2: img2, 3: img3, 4: img4}
    for idx, y, x in order:
        mask_img[y:y + img_shape1[0], x:x + img_shape1[1]] = imgs_map[idx]

    res = [idx for idx, _, _ in order]
    return mask_img.astype(np.uint8), res, height_factor, width_factor
