"""
图像基本操作模块
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List, Union


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    将彩色图像转换为灰度图像
    
    Args:
        image: 输入图像
        
    Returns:
        灰度图像
    """
    if len(image.shape) == 2:
        return image.copy()  # 已经是灰度图像
    
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def split_channels(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    分离彩色图像的通道
    
    Args:
        image: 输入彩色图像
        
    Returns:
        R, G, B通道图像的元组
    """
    if len(image.shape) != 3 or image.shape[2] != 3:
        raise ValueError("输入必须是彩色图像")
    
    # 分离通道
    r_channel = image[:, :, 0].copy()
    g_channel = image[:, :, 1].copy()
    b_channel = image[:, :, 2].copy()
    
    return r_channel, g_channel, b_channel


def merge_channels(r_channel: np.ndarray, g_channel: np.ndarray, 
                  b_channel: np.ndarray) -> np.ndarray:
    """
    合并通道为彩色图像
    
    Args:
        r_channel: R通道图像
        g_channel: G通道图像
        b_channel: B通道图像
        
    Returns:
        合并后的彩色图像
    """
    # 检查通道尺寸是否一致
    if r_channel.shape != g_channel.shape or r_channel.shape != b_channel.shape:
        raise ValueError("所有通道的尺寸必须相同")
    
    # 合并通道
    merged_image = np.zeros((r_channel.shape[0], r_channel.shape[1], 3), dtype=np.uint8)
    merged_image[:, :, 0] = r_channel
    merged_image[:, :, 1] = g_channel
    merged_image[:, :, 2] = b_channel
    
    return merged_image


def adjust_brightness(image: np.ndarray, factor: float) -> np.ndarray:
    """
    调整图像亮度
    
    Args:
        image: 输入图像
        factor: 亮度调整因子，>1增加亮度，<1降低亮度
        
    Returns:
        调整后的图像
    """
    # 创建一个与原图像相同大小的全零数组
    adjusted = np.zeros_like(image, dtype=np.float32)
    
    # 应用亮度调整
    adjusted = image.astype(np.float32) * factor
    
    # 裁剪值到[0, 255]范围
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    
    return adjusted


def adjust_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """
    调整图像对比度
    
    Args:
        image: 输入图像
        factor: 对比度调整因子，>1增加对比度，<1降低对比度
        
    Returns:
        调整后的图像
    """
    # 计算图像平均值
    mean = np.mean(image, dtype=np.float32)
    
    # 创建一个与原图像相同大小的全零数组
    adjusted = np.zeros_like(image, dtype=np.float32)
    
    # 应用对比度调整公式: new_value = mean + factor * (old_value - mean)
    adjusted = mean + factor * (image.astype(np.float32) - mean)
    
    # 裁剪值到[0, 255]范围
    adjusted = np.clip(adjusted, 0, 255).astype(np.uint8)
    
    return adjusted


def flip_image(image: np.ndarray, flip_code: int) -> np.ndarray:
    """
    翻转图像
    
    Args:
        image: 输入图像
        flip_code: 翻转代码
            0: 沿x轴翻转（上下翻转）
            1: 沿y轴翻转（左右翻转）
            -1: 同时沿x轴和y轴翻转（上下左右翻转）
        
    Returns:
        翻转后的图像
    """
    if flip_code not in [0, 1, -1]:
        raise ValueError("flip_code必须是0, 1或-1")
    
    return cv2.flip(image, flip_code)


def add_noise(image: np.ndarray, noise_type: str, 
             param: Union[float, Tuple[float, float]] = 0.01) -> np.ndarray:
    """
    向图像添加噪声
    
    Args:
        image: 输入图像
        noise_type: 噪声类型，可选'gaussian'（高斯噪声）, 'salt_pepper'（椒盐噪声）
        param: 噪声参数
            对于高斯噪声，表示标准差
            对于椒盐噪声，表示噪声比例或(salt_prob, pepper_prob)元组
        
    Returns:
        添加噪声后的图像
    """
    image_noisy = image.copy().astype(np.float32)
    
    if noise_type == 'gaussian':
        # 高斯噪声
        std_dev = param
        noise = np.random.normal(0, std_dev, image.shape).astype(np.float32)
        image_noisy += noise
        
    elif noise_type == 'salt_pepper':
        # 椒盐噪声
        if isinstance(param, tuple):
            salt_prob, pepper_prob = param
        else:
            salt_prob = pepper_prob = param / 2
        
        # 生成随机数组
        salt_mask = np.random.random(image.shape[:2]) < salt_prob
        pepper_mask = np.random.random(image.shape[:2]) < pepper_prob
        
        # 应用椒盐噪声
        if len(image.shape) == 2:  # 灰度图像
            image_noisy[salt_mask] = 255
            image_noisy[pepper_mask] = 0
        else:  # 彩色图像
            for i in range(image.shape[2]):
                image_noisy[salt_mask, i] = 255
                image_noisy[pepper_mask, i] = 0
    
    else:
        raise ValueError(f"不支持的噪声类型: {noise_type}")
    
    # 裁剪值到[0, 255]范围
    image_noisy = np.clip(image_noisy, 0, 255).astype(np.uint8)
    
    return image_noisy


def calculate_histogram(image: np.ndarray, bins: int = 256) -> np.ndarray:
    """
    计算图像直方图
    
    Args:
        image: 输入图像
        bins: 直方图的柱数
        
    Returns:
        直方图数组
    """
    if len(image.shape) == 2:  # 灰度图像
        hist = cv2.calcHist([image], [0], None, [bins], [0, 256])
        return hist.flatten()
    
    elif len(image.shape) == 3 and image.shape[2] == 3:  # 彩色图像
        hist_r = cv2.calcHist([image], [0], None, [bins], [0, 256])
        hist_g = cv2.calcHist([image], [1], None, [bins], [0, 256])
        hist_b = cv2.calcHist([image], [2], None, [bins], [0, 256])
        return hist_r.flatten(), hist_g.flatten(), hist_b.flatten()
    
    else:
        raise ValueError("不支持的图像格式")


def gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    """
    对图像进行伽马校正
    
    Args:
        image: 输入图像
        gamma: 伽马值，<1使暗区更亮，>1使亮区更暗
        
    Returns:
        伽马校正后的图像
    """
    # 归一化到[0, 1]
    normalized = image.astype(np.float32) / 255.0
    
    # 应用伽马校正
    corrected = np.power(normalized, gamma)
    
    # 转换回[0, 255]
    corrected = np.clip(corrected * 255.0, 0, 255).astype(np.uint8)
    
    return corrected
