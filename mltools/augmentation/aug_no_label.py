import copy
import random
from multiprocessing import Pool
from typing import List

import numpy as np
from skimage import io
from tqdm import tqdm

from mltools import __CPUS__, split_file_name
from mltools.augmentation import AugmentationTypes
from mltools.augmentation.base import BaseAugmentation
from mltools.augmentation.nolabel import *
from mltools.augmentation.nolabel.optional.resize import img_resize_with_shape
from mltools.decorators.incomplete_feature import IncompleteFeature
from mltools.log.logger import logger


@IncompleteFeature(message="multi processing development is incomplete")
class NoLabelAugmentation(BaseAugmentation):
    def from_config(self, config: dict):
        return super().from_config(config)

    def append(self, img_path):
        return super().append(img_path)

    def __init__(
        self,
        imgs: List[str],
        parallel: bool = False,
        saved_path: str = "",
        aug_number: int = 1,
        aug_methods: List[str] = None,
        optional_methods: List[str] = None,
    ) -> None:
        if aug_methods is None:
            aug_methods = ["noise", "rotation", "trans", "flip", "zoom"]
        if optional_methods is None:
            optional_methods = []

        super().__init__(
            imgs, parallel, saved_path, aug_number, aug_methods, optional_methods
        )
        self.aug_type = AugmentationTypes.IMAGE_ONLY

    def _maybe_parallel(self):
        return Pool(__CPUS__ - 1) if self.parallel else None

    def _process_images(self, process_func, filename_pattern: str):
        """通用图片处理模板
        process_func: 输入图片，返回(处理后图片, 额外信息list)
        filename_pattern: 格式化字符串，形如 "flip-{}-{}-{}.jpg"
        """
        img_count = 0
        for img_path in self.imgs:
            img_count += 1
            img = io.imread(img_path)
            for j in range(self.aug_number):
                result_img, extra_info = process_func(img)
                io.imsave(
                    self.saved_path
                    + filename_pattern.format(split_file_name(img_path), img_count, j, *extra_info),
                    result_img,
                )

    def only_flip(self, flip_list=None):
        if flip_list is None:
            flip_list = [1, 0, -1]
        self._process_images(
            lambda img: (random.choice(img_flip(img, flip_list)), []),
            "flip-{}-{}-{}.jpg",
        )

    def only_noise(self, noise_types=None):
        if noise_types is None:
            noise_types = []
        self._process_images(
            lambda img: (img_noise(img, noise_types), []),
            "noise-{}-{}-{}.jpg",
        )

    def only_rotation(self):
        self._process_images(
            lambda img: (
                img_rotation(img, angle := random.randint(-180, 180)),
                [angle],
            ),
            "rotation-{}-{}-{}-{}.jpg",
        )

    def only_translation(self):
        self._process_images(
            lambda img: (img_translation(img), []),
            "trans-{}-{}-{}.jpg",
        )

    def only_zoom(self):
        self._process_images(
            lambda img: (
                img_zoom(img, factor := round(random.uniform(0.5, 1.5), 2)),
                [factor],
            ),
            "zoom-{}-{}-{}-{}.jpg",
        )

    def only_crop(self):
        methods_list = [
            multi_polygon_crop,
            multi_rectangle_crop,
            polygon_crop,
            rectangle_crop,
        ]

        def process(img):
            method = random.choice(methods_list)
            return method(img), [method.__name__]

        self._process_images(
            process,
            "crop-{}-{}-{}-{}.jpg",
        )

    def only_cutmix(self):
        if len(self.imgs) < 2:
            return
        for i in range(self.aug_number):
            img_pair = random.sample(self.imgs, k=2)
            img1 = io.imread(img_pair[0])
            img2 = io.imread(img_pair[1])
            factor = random.uniform(0.3, 0.7)
            result = cutmix(img1, img2, factor)
            io.imsave(
                self.saved_path
                + "cutmix-{}-{}-{}-{}.jpg".format(
                    split_file_name(img_pair[0]),
                    split_file_name(img_pair[1]),
                    i,
                    factor,
                ),
                result,
            )

    def only_distort(self):
        self._process_images(
            lambda img: (img_distort(img), []),
            "distort-{}-{}-{}.jpg",
        )

    def only_inpaint(self, reshape: bool = True):
        methods_list = [polygon_inpaint, rectangle_inpaint]

        def process(img):
            if reshape:
                img = img_resize_with_shape(img, 128, 128)
            method = random.choice(methods_list)
            return method(img), [method.__name__]

        self._process_images(
            process,
            "inpaint-{}-{}-{}-{}.jpg",
        )

    def only_mixup(self):
        if len(self.imgs) < 2:
            return
        for i in range(self.aug_number):
            img_pair = random.sample(self.imgs, k=2)
            img1 = io.imread(img_pair[0])
            img2 = io.imread(img_pair[1])
            factor = random.uniform(0.3, 0.7)
            result = mixup(img1, img2, factor)
            io.imsave(
                self.saved_path
                + "mixup-{}-{}-{}-{}.jpg".format(
                    split_file_name(img_pair[0]),
                    split_file_name(img_pair[1]),
                    i,
                    factor,
                ),
                result,
            )

    def only_mosaic(self):
        if len(self.imgs) == 0:
            return
        for i in range(self.aug_number):
            imgs_sample = random.sample(self.imgs, k=4)
            imgs = [io.imread(p) for p in imgs_sample]

            result, _, f1, f2 = mosaic_img_no_reshape(
                imgs,
                width_factor=random.uniform(0.3, 0.7),
                height_factor=random.uniform(0.3, 0.7),
            )
            io.imsave(
                self.saved_path
                + "mosaic-{}-{}-{}-{}-{}-{}-{}.jpg".format(
                    *(split_file_name(p) for p in imgs_sample), i, f1, f2
                ),
                result,
            )

    def only_resize(self):
        self._process_images(
            lambda img: (
                img_resize(img, f1 := random.uniform(0.1, 0.9), f2 := random.uniform(0.1, 0.9)),
                [f1, f2],
            ),
            "resize-{}-{}-{}-{}-{}.jpg",
        )

    def go(self):
        """本来想命名为 `process` 的，但是因为和很多函数名冲突，就改为`go`了"""
        pool = self._maybe_parallel()

        if self.config == {}:
            augs = copy.deepcopy(self.aug_methods)
            if self.optional_methods:
                augs.extend(self.optional_methods)

            if pool is None:
                for idx, img_path in enumerate(self.imgs):
                    img = io.imread(img_path)
                    random_aug(img, idx, augs, self.aug_number, self.saved_path)
            else:
                pool_list = []
                for idx, img_path in enumerate(self.imgs):
                    img = io.imread(img_path)
                    res = pool.apply_async(
                        random_aug, (img, idx, augs, self.aug_number, self.saved_path)
                    )
                    pool_list.append(res)

                logger.info(f"successfully create {len(pool_list)} tasks")

                for pr in tqdm(pool_list):
                    _ = pr.get()

                logger.info("Done!")


def random_aug(
    img: np.ndarray,
    index=0,
    aug_methods=None,
    aug_number=1,
    saved_path="",
):
    """这个方法中所有的增广方式都是随机的,
    @ index: 图片编号
    """
    if aug_methods is None:
        aug_methods = []

    augs = aug_methods
    # 不可能每种方式都增广一遍，采用随机的方式，随到1的时候增广
    l = np.random.randint(2, size=len(augs))
    if np.sum(l) == 0:
        l[0] = 1

    l = l.tolist()
    paired = list(zip(augs, l))

    for r in range(aug_number):
        img_aug = img.copy()

        for method_name, do_aug in paired:
            if do_aug == 1:
                if method_name == "noise":
                    img_aug = img_noise(img_aug)

                elif method_name == "rotation":
                    img_aug = img_rotation(img_aug)

                elif method_name == "trans":
                    img_aug = img_translation(img_aug)

                elif method_name == "zoom":
                    zoom_factor = random.uniform(0.8, 1.8)
                    img_aug = img_zoom(img_aug, zoom_factor)

                elif method_name == "flip":
                    img_list = img_flip(img_aug)
                    img_aug = random.choice(img_list)

                elif method_name == "crop":
                    methods_list = [
                        multi_polygon_crop,
                        multi_rectangle_crop,
                        polygon_crop,
                        rectangle_crop,
                    ]
                    method = random.choice(methods_list)
                    img_aug = method(img_aug)

                elif method_name == "distort":
                    img_aug = img_distort(img_aug)

                elif method_name == "inpaint":
                    methods_list = [polygon_inpaint, rectangle_inpaint]
                    method = random.choice(methods_list)
                    img_aug = method(img_aug)

                elif method_name == "mosaic":
                    img_aug, _, _, _ = mosaic_img_no_reshape(
                        [img_aug, img_aug, img_aug, img_aug]
                    )

                elif method_name == "resize":
                    img_aug = img_resize(img_aug)

        io.imsave(saved_path + f"round{r}-{index}.jpg", img_aug)


def random_aug_stream(
    img: np.ndarray,
    aug_methods=None,
    aug_number=1,
):
    """
    随机增广，流式返回增广后的图片
    :param img: 输入图片，np.ndarray
    :param aug_methods: 可用的增广方法列表
    :param aug_number: 总共生成多少组增广图片
    :yield: 每次返回一张增广后的图片，类型为 np.ndarray
    """
    if aug_methods is None:
        aug_methods = [
            "noise",
            "rotation",
            "trans",
            "zoom",
            "flip",
            "crop",
            "distort",
            "inpaint",
            "mosaic",
            "resize",
        ]

    augs = aug_methods
    l = np.random.randint(2, size=len(augs))
    if np.sum(l) == 0:
        l[0] = 1

    l = l.tolist()
    paired = list(zip(augs, l))

    for r in range(aug_number):
        aug_img = img.copy()

        for method_name, do_aug in paired:
            if do_aug == 1:
                if method_name == "noise":
                    aug_img = img_noise(aug_img)

                elif method_name == "rotation":
                    aug_img = img_rotation(aug_img)

                elif method_name == "trans":
                    aug_img = img_translation(aug_img)

                elif method_name == "zoom":
                    zoom_factor = random.uniform(0.8, 1.8)
                    aug_img = img_zoom(aug_img, zoom_factor)

                elif method_name == "flip":
                    img_list = img_flip(aug_img)
                    aug_img = random.choice(img_list)

                elif method_name == "crop":
                    methods_list = [
                        multi_polygon_crop,
                        multi_rectangle_crop,
                        polygon_crop,
                        rectangle_crop,
                    ]
                    method = random.choice(methods_list)
                    aug_img = method(aug_img)

                elif method_name == "distort":
                    aug_img = img_distort(aug_img)

                elif method_name == "inpaint":
                    methods_list = [polygon_inpaint, rectangle_inpaint]
                    method = random.choice(methods_list)
                    aug_img = method(aug_img)

                elif method_name == "mosaic":
                    aug_img, _, _, _ = mosaic_img_no_reshape(
                        [aug_img, aug_img, aug_img, aug_img]
                    )

                elif method_name == "resize":
                    aug_img = img_resize(aug_img)

        yield aug_img
