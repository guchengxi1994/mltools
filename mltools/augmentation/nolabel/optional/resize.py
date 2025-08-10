import numpy as np
import skimage


def img_resize(img: np.ndarray, height_factor=1, width_factor=1):
    """
    Resize an image by a height and width factor.
    """
    img_shape = img.shape
    resized_img = skimage.transform.resize(
        img,
        (int(height_factor * img_shape[0]), int(width_factor * img_shape[1])),
        preserve_range=True,
    )
    return resized_img.astype(np.uint8)


def img_resize_with_shape(img: np.ndarray, height: int, width: int):
    """
    Resize an image to a specific height and width.
    """
    resized_img = skimage.transform.resize(
        img,
        (height, width),
        preserve_range=True,
    )
    return resized_img.astype(np.uint8)
