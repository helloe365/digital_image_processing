"""
形态学操作模块
"""
import cv2
import numpy as np
from typing import Tuple, Optional, Union


def create_structuring_element(shape: str, size: Tuple[int, int]) -> np.ndarray:
    """
    创建结构元素
    
    Args:
        shape: 结构元素形状，可选'rect', 'ellipse', 'cross'
        size: 结构元素大小 (width, height)
        
    Returns:
        结构元素
    """
    if shape == 'rect':
        return cv2.getStructuringElement(cv2.MORPH_RECT, size)
    elif shape == 'ellipse':
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)
    elif shape == 'cross':
        return cv2.getStructuringElement(cv2.MORPH_CROSS, size)
    else:
        raise ValueError(f"不支持的结构元素形状: {shape}")


def erosion(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    腐蚀操作
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        iterations: 迭代次数
        
    Returns:
        腐蚀后的图像
    """
    return cv2.erode(image, kernel, iterations=iterations)


def dilation(image: np.ndarray, kernel: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    膨胀操作
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        iterations: 迭代次数
        
    Returns:
        膨胀后的图像
    """
    return cv2.dilate(image, kernel, iterations=iterations)


def opening(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    开运算（先腐蚀后膨胀）
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        
    Returns:
        开运算后的图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)


def closing(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    闭运算（先膨胀后腐蚀）
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        
    Returns:
        闭运算后的图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)


def morphological_gradient(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    形态学梯度（膨胀减腐蚀）
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        
    Returns:
        形态学梯度图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)


def top_hat(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    顶帽变换（原图像减去开运算结果）
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        
    Returns:
        顶帽变换后的图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)


def black_hat(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    黑帽变换（闭运算结果减去原图像）
    
    Args:
        image: 输入图像（二值或灰度）
        kernel: 结构元素
        
    Returns:
        黑帽变换后的图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, kernel)


def hit_miss_transform(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    击中击不中变换
    
    Args:
        image: 输入图像（二值）
        kernel: 结构元素
        
    Returns:
        变换后的图像
    """
    return cv2.morphologyEx(image, cv2.MORPH_HITMISS, kernel)


def skeletonize(image: np.ndarray) -> np.ndarray:
    """
    骨架提取
    
    Args:
        image: 输入图像（二值）
        
    Returns:
        骨架图像
    """
    # 确保图像是二值的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    
    # 创建输出图像
    skeleton = np.zeros_like(binary)
    
    # 创建结构元素
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    
    # 迭代直到图像为空
    img = binary.copy()
    while cv2.countNonZero(img) > 0:
        # 执行开运算
        eroded = cv2.erode(img, kernel)
        opened = cv2.dilate(eroded, kernel)
        
        # 提取骨架部分
        temp = cv2.subtract(img, opened)
        
        # 添加到结果中
        skeleton = cv2.bitwise_or(skeleton, temp)
        
        # 继续腐蚀
        img = eroded.copy()
    
    return skeleton


def connected_components(image: np.ndarray, connectivity: int = 8) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """
    连通区域分析
    
    Args:
        image: 输入图像（二值）
        connectivity: 连通性，可选4或8
        
    Returns:
        (连通区域数量, 标记图像, 每个标记的统计信息, 每个标记的质心)
    """
    # 确保图像是二值的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    
    # 执行连通区域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary, connectivity=connectivity)
    
    return num_labels, labels, stats, centroids


def watershed_segmentation(image: np.ndarray, markers: np.ndarray) -> np.ndarray:
    """
    分水岭分割
    
    Args:
        image: 输入图像（彩色）
        markers: 标记图像
        
    Returns:
        分割结果图像
    """
    # 确保图像是彩色的
    if len(image.shape) == 2:
        image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        image_color = image.copy()
    
    # 执行分水岭分割
    markers = markers.astype(np.int32)
    cv2.watershed(image_color, markers)
    
    return markers
