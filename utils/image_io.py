"""
图像读写相关的工具函数
"""
import os
import cv2
import numpy as np
from typing import Tuple, Union, List, Optional

def read_image(image_path: str, grayscale: bool = False) -> np.ndarray:
    """
    读取图像文件

    Args:
        image_path: 图像文件路径
        grayscale: 是否以灰度模式读取

    Returns:
        图像数组
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"图像文件不存在: {image_path}")

    if grayscale:
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    else:
        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为RGB格式

    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")

    return image


def save_image(image: np.ndarray, save_path: str, use_images_folder: bool = True) -> bool:
    """
    保存图像到文件

    Args:
        image: 图像数组
        save_path: 保存路径
        use_images_folder: 是否使用images文件夹作为默认保存位置

    Returns:
        是否保存成功
    """
    # 如果启用images文件夹且save_path不是绝对路径
    if use_images_folder and not os.path.isabs(save_path):
        # 获取文件名
        filename = os.path.basename(save_path)
        # 构建新的保存路径到images文件夹
        images_folder = os.path.join(os.getcwd(), 'images')
        save_path = os.path.join(images_folder, filename)

    # 确保目录存在
    directory = os.path.dirname(save_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory)

    # 如果是RGB格式，转换为BGR格式（OpenCV保存格式）
    if len(image.shape) == 3 and image.shape[2] == 3:
        image_to_save = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    else:
        image_to_save = image

    return cv2.imwrite(save_path, image_to_save)


def resize_image(image: np.ndarray, width: Optional[int] = None,
                height: Optional[int] = None,
                keep_aspect_ratio: bool = True) -> np.ndarray:
    """
    调整图像大小

    Args:
        image: 输入图像
        width: 目标宽度，如果为None则根据高度和原始比例计算
        height: 目标高度，如果为None则根据宽度和原始比例计算
        keep_aspect_ratio: 是否保持原始宽高比

    Returns:
        调整大小后的图像
    """
    h, w = image.shape[:2]

    if width is None and height is None:
        return image

    if keep_aspect_ratio:
        if width is None:
            aspect_ratio = w / h
            width = int(height * aspect_ratio)
        elif height is None:
            aspect_ratio = h / w
            height = int(width * aspect_ratio)
        else:
            # 如果同时指定了宽度和高度，但要保持比例，则以宽度为准
            aspect_ratio = h / w
            height = int(width * aspect_ratio)
    else:
        # 如果不需要保持比例，但某一维度未指定，则使用原始尺寸
        width = width if width is not None else w
        height = height if height is not None else h

    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def rotate_image(image: np.ndarray, angle: float,
                center: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    旋转图像

    Args:
        image: 输入图像
        angle: 旋转角度（度），正值表示逆时针旋转
        center: 旋转中心点，默认为图像中心

    Returns:
        旋转后的图像
    """
    h, w = image.shape[:2]

    if center is None:
        center = (w // 2, h // 2)

    # 获取旋转矩阵
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    # 执行旋转
    rotated_image = cv2.warpAffine(image, rotation_matrix, (w, h))

    return rotated_image


def crop_image(image: np.ndarray, x: int, y: int, width: int, height: int) -> np.ndarray:
    """
    裁剪图像

    Args:
        image: 输入图像
        x: 左上角x坐标
        y: 左上角y坐标
        width: 裁剪宽度
        height: 裁剪高度

    Returns:
        裁剪后的图像
    """
    h, w = image.shape[:2]

    # 确保裁剪区域在图像范围内
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    width = min(width, w - x)
    height = min(height, h - y)

    return image[y:y+height, x:x+width].copy()


def get_image_info(image: np.ndarray) -> dict:
    """
    获取图像基本信息

    Args:
        image: 输入图像

    Returns:
        包含图像信息的字典
    """
    if image is None:
        return {"error": "无效的图像"}

    info = {
        "shape": image.shape,
        "height": image.shape[0],
        "width": image.shape[1],
        "channels": image.shape[2] if len(image.shape) > 2 else 1,
        "dtype": str(image.dtype),
        "min_value": int(np.min(image)),
        "max_value": int(np.max(image)),
        "mean_value": float(np.mean(image)),
    }

    return info
