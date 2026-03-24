"""
空域变换模块
"""
import cv2
import numpy as np
from typing import Tuple, Optional, List, Union


def histogram_equalization(image: np.ndarray) -> np.ndarray:
    """
    直方图均衡化
    
    Args:
        image: 输入图像
        
    Returns:
        均衡化后的图像
    """
    if len(image.shape) == 2:  # 灰度图像
        return cv2.equalizeHist(image)
    
    elif len(image.shape) == 3 and image.shape[2] == 3:  # 彩色图像
        # 转换到YUV颜色空间
        yuv_image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
        
        # 对Y通道进行直方图均衡化
        yuv_image[:, :, 0] = cv2.equalizeHist(yuv_image[:, :, 0])
        
        # 转换回RGB颜色空间
        equalized = cv2.cvtColor(yuv_image, cv2.COLOR_YUV2RGB)
        
        return equalized
    
    else:
        raise ValueError("不支持的图像格式")


def adaptive_histogram_equalization(image: np.ndarray, 
                                  clip_limit: float = 2.0, 
                                  tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """
    自适应直方图均衡化（CLAHE）
    
    Args:
        image: 输入图像
        clip_limit: 对比度限制
        tile_grid_size: 网格大小
        
    Returns:
        均衡化后的图像
    """
    # 创建CLAHE对象
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    
    if len(image.shape) == 2:  # 灰度图像
        return clahe.apply(image)
    
    elif len(image.shape) == 3 and image.shape[2] == 3:  # 彩色图像
        # 转换到LAB颜色空间
        lab_image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        
        # 对L通道应用CLAHE
        lab_image[:, :, 0] = clahe.apply(lab_image[:, :, 0])
        
        # 转换回RGB颜色空间
        equalized = cv2.cvtColor(lab_image, cv2.COLOR_LAB2RGB)
        
        return equalized
    
    else:
        raise ValueError("不支持的图像格式")


def threshold_binary(image: np.ndarray, threshold: float, 
                    max_value: float = 255, 
                    threshold_type: int = cv2.THRESH_BINARY) -> Tuple[float, np.ndarray]:
    """
    图像二值化
    
    Args:
        image: 输入图像（灰度）
        threshold: 阈值
        max_value: 超过阈值时的值
        threshold_type: 阈值类型
            cv2.THRESH_BINARY: 超过阈值取max_value，否则取0
            cv2.THRESH_BINARY_INV: 超过阈值取0，否则取max_value
            cv2.THRESH_TRUNC: 超过阈值取阈值，否则不变
            cv2.THRESH_TOZERO: 超过阈值不变，否则取0
            cv2.THRESH_TOZERO_INV: 超过阈值取0，否则不变
        
    Returns:
        (使用的阈值, 二值化图像)
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    ret, thresh = cv2.threshold(gray, threshold, max_value, threshold_type)
    
    return ret, thresh


def adaptive_threshold(image: np.ndarray, max_value: float = 255, 
                      adaptive_method: int = cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                      threshold_type: int = cv2.THRESH_BINARY,
                      block_size: int = 11, C: float = 2) -> np.ndarray:
    """
    自适应阈值二值化
    
    Args:
        image: 输入图像（灰度）
        max_value: 超过阈值时的值
        adaptive_method: 自适应方法
            cv2.ADAPTIVE_THRESH_MEAN_C: 阈值是邻域的平均值减去常数C
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C: 阈值是邻域的高斯加权平均值减去常数C
        threshold_type: 阈值类型
            cv2.THRESH_BINARY: 超过阈值取max_value，否则取0
            cv2.THRESH_BINARY_INV: 超过阈值取0，否则取max_value
        block_size: 计算阈值的邻域大小
        C: 从平均值或加权平均值中减去的常数
        
    Returns:
        二值化图像
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 确保block_size是奇数
    if block_size % 2 == 0:
        block_size += 1
    
    return cv2.adaptiveThreshold(gray, max_value, adaptive_method, 
                               threshold_type, block_size, C)


def otsu_threshold(image: np.ndarray, max_value: float = 255) -> Tuple[float, np.ndarray]:
    """
    Otsu自动阈值二值化
    
    Args:
        image: 输入图像（灰度）
        max_value: 超过阈值时的值
        
    Returns:
        (使用的阈值, 二值化图像)
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    ret, thresh = cv2.threshold(gray, 0, max_value, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    return ret, thresh


def piecewise_linear_transform(image: np.ndarray, 
                              breakpoints: List[Tuple[int, int]]) -> np.ndarray:
    """
    分段线性变换
    
    Args:
        image: 输入图像
        breakpoints: 变换的断点列表，每个断点是(输入值, 输出值)的元组
        
    Returns:
        变换后的图像
    """
    # 创建查找表
    lut = np.zeros(256, dtype=np.uint8)
    
    # 按输入值排序断点
    breakpoints.sort(key=lambda x: x[0])
    
    # 填充查找表
    for i in range(len(breakpoints) - 1):
        x1, y1 = breakpoints[i]
        x2, y2 = breakpoints[i + 1]
        
        # 计算斜率和截距
        if x2 - x1 != 0:
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1
            
            # 填充这个区间的查找表
            for x in range(x1, x2 + 1):
                y = int(slope * x + intercept)
                lut[x] = np.clip(y, 0, 255)
    
    # 应用查找表
    return cv2.LUT(image, lut)


def log_transform(image: np.ndarray, c: float = 1.0) -> np.ndarray:
    """
    对数变换
    
    Args:
        image: 输入图像
        c: 缩放常数
        
    Returns:
        变换后的图像
    """
    # 将图像转换为浮点型
    float_image = image.astype(np.float32)
    
    # 应用对数变换: s = c * log(1 + r)
    log_image = c * np.log1p(float_image)
    
    # 归一化到[0, 255]
    normalized = np.zeros_like(log_image)
    cv2.normalize(log_image, normalized, 0, 255, cv2.NORM_MINMAX)
    
    return normalized.astype(np.uint8)


def power_law_transform(image: np.ndarray, gamma: float, c: float = 1.0) -> np.ndarray:
    """
    幂律（伽马）变换
    
    Args:
        image: 输入图像
        gamma: 伽马值
        c: 缩放常数
        
    Returns:
        变换后的图像
    """
    # 将图像归一化到[0, 1]
    normalized = image.astype(np.float32) / 255.0
    
    # 应用幂律变换: s = c * r^gamma
    power_image = c * np.power(normalized, gamma)
    
    # 转换回[0, 255]
    result = np.clip(power_image * 255.0, 0, 255).astype(np.uint8)
    
    return result
