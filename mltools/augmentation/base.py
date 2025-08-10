import os
from abc import ABC, abstractmethod
from typing import List


class BaseAugmentation(ABC):
    @abstractmethod
    def from_config(self, c: dict):
        self.config = c

    @abstractmethod
    def append(self, img_path):
        self.imgs.append(img_path)

    @abstractmethod
    def __init__(
        self,
        imgs: List[str],
        parallel: bool = False,
        saved_path: str = "",
        aug_number: int = 1,
        aug_methods: List[str] = ["noise", "rotation", "trans", "flip", "zoom"],
        optional_methods: List[str] = [],
    ) -> None:
        """
        @ imgs : 增广图片数组
        @ parallel : 是否并行（多进程）
        @ saved_path : 结果保存路径，可不填
        @ aug_number : 增广数量
        @ aug_methods : 增广用到的方法，默认的有 "noise", "rotation", "trans", "flip", "zoom"
        @ optional_methods : 增广用到的可选方法，默认为空数组,包括 crop, cutmix, cutout, distort, inpaint,
                            mixup, mosaic, resize
        """
        self.imgs = imgs
        self.parallel = parallel
        self.saved_path = saved_path
        self.aug_number = aug_number
        self.aug_methods = aug_methods
        self.optional_methods = optional_methods
        self.config = {}
        self.__prepare()

    def __prepare(self):
        if self.saved_path != "":
            if os.path.exists(self.saved_path):
                pass
            else:
                if not os.path.exists(self.saved_path):
                    os.mkdir(self.saved_path)
        else:
            if not os.path.exists("results"):
                os.mkdir("results")
            self.saved_path = "./results/"
