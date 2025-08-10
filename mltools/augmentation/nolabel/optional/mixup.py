import numpy as np
from skimage import io
from skimage.transform import resize


def mixup(img1: np.ndarray, img2: np.ndarray, factor: float = 0.5):

    img_shape = img1.shape
    img2 = resize(img2, (img_shape[1], img_shape[0]), preserve_range=True)

    return np.array(factor * img1 + (1 - factor) * img2, dtype=np.uint8)
