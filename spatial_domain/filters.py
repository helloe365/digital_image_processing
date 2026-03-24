"""
空域滤波器模块
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Union


def mean_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    均值滤波
    
    Args:
        image: 输入图像
        kernel_size: 滤波核大小
        
    Returns:
        滤波后的图像
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # 确保核大小是奇数
    
    return cv2.blur(image, (kernel_size, kernel_size))


def gaussian_filter(image: np.ndarray, kernel_size: int = 3, 
                   sigma: float = 0) -> np.ndarray:
    """
    高斯滤波
    
    Args:
        image: 输入图像
        kernel_size: 滤波核大小
        sigma: 高斯核标准差，0表示自动计算
        
    Returns:
        滤波后的图像
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # 确保核大小是奇数
    
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)


def median_filter(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    中值滤波
    
    Args:
        image: 输入图像
        kernel_size: 滤波核大小
        
    Returns:
        滤波后的图像
    """
    if kernel_size % 2 == 0:
        kernel_size += 1  # 确保核大小是奇数
    
    return cv2.medianBlur(image, kernel_size)


def bilateral_filter(image: np.ndarray, d: int = 9, 
                    sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
    """
    双边滤波（保边滤波）
    
    Args:
        image: 输入图像
        d: 滤波直径
        sigma_color: 颜色空间的标准差
        sigma_space: 坐标空间的标准差
        
    Returns:
        滤波后的图像
    """
    return cv2.bilateralFilter(image, d, sigma_color, sigma_space)


def laplacian_filter(image: np.ndarray, kernel_size: int = 3, 
                    scale: float = 1, delta: float = 0) -> np.ndarray:
    """
    拉普拉斯滤波（边缘检测）
    
    Args:
        image: 输入图像
        kernel_size: 滤波核大小
        scale: 缩放因子
        delta: 偏移值
        
    Returns:
        滤波后的图像
    """
    # 如果是彩色图像，先转换为灰度图像
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 应用拉普拉斯滤波
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=kernel_size, scale=scale, delta=delta)
    
    # 转换为绝对值并归一化到[0, 255]
    abs_laplacian = np.absolute(laplacian)
    normalized = np.uint8(np.clip(abs_laplacian, 0, 255))
    
    return normalized


def sobel_filter(image: np.ndarray, dx: int = 1, dy: int = 1, 
                kernel_size: int = 3, scale: float = 1, delta: float = 0) -> np.ndarray:
    """
    Sobel滤波（边缘检测）
    
    Args:
        image: 输入图像
        dx: x方向导数阶数
        dy: y方向导数阶数
        kernel_size: 滤波核大小
        scale: 缩放因子
        delta: 偏移值
        
    Returns:
        滤波后的图像
    """
    # 如果是彩色图像，先转换为灰度图像
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 应用Sobel滤波
    sobel = cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=kernel_size, scale=scale, delta=delta)
    
    # 转换为绝对值并归一化到[0, 255]
    abs_sobel = np.absolute(sobel)
    normalized = np.uint8(np.clip(abs_sobel, 0, 255))
    
    return normalized


def canny_edge_detector(image: np.ndarray, threshold1: float = 100, 
                       threshold2: float = 200, aperture_size: int = 3,
                       l2gradient: bool = False) -> np.ndarray:
    """
    Canny边缘检测
    
    Args:
        image: 输入图像
        threshold1: 第一个阈值
        threshold2: 第二个阈值
        aperture_size: Sobel算子的孔径大小
        l2gradient: 是否使用L2范数计算图像梯度幅值
        
    Returns:
        边缘检测结果图像
    """
    # 如果是彩色图像，先转换为灰度图像
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 应用Canny边缘检测
    edges = cv2.Canny(gray, threshold1, threshold2, 
                     apertureSize=aperture_size, L2gradient=l2gradient)
    
    return edges


def unsharp_masking(image: np.ndarray, kernel_size: int = 5, 
                   sigma: float = 1.0, amount: float = 1.0) -> np.ndarray:
    """
    非锐化掩蔽（图像锐化）
    
    Args:
        image: 输入图像
        kernel_size: 高斯核大小
        sigma: 高斯核标准差
        amount: 锐化强度
        
    Returns:
        锐化后的图像
    """
    # 应用高斯模糊
    blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), sigma)
    
    # 计算锐化图像: 原图 + amount * (原图 - 模糊图)
    sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
    
    return sharpened


def custom_filter(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    应用自定义滤波核
    
    Args:
        image: 输入图像
        kernel: 自定义滤波核
        
    Returns:
        滤波后的图像
    """
    return cv2.filter2D(image, -1, kernel)
