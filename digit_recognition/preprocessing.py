"""
手写数字识别预处理模块
"""
import cv2
import numpy as np
from typing import Tuple, List, Optional, Union


def preprocess_image(image: np.ndarray, target_size: Tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    预处理图像用于手写数字识别
    
    Args:
        image: 输入图像
        target_size: 目标大小
        
    Returns:
        预处理后的图像
    """
    # 转换为灰度图像
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 二值化
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 调整大小
    resized = cv2.resize(binary, target_size, interpolation=cv2.INTER_AREA)
    
    # 归一化到[0, 1]
    normalized = resized.astype(np.float32) / 255.0
    
    return normalized


def extract_digits(image: np.ndarray, min_area: int = 100, 
                  padding: int = 5) -> List[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    从图像中提取数字区域
    
    Args:
        image: 输入图像
        min_area: 最小区域面积，用于过滤噪声
        padding: 提取区域时的填充大小
        
    Returns:
        提取的数字图像列表和对应的边界框 [(digit_image, (x, y, w, h)), ...]
    """
    # 转换为灰度图像
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 二值化
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 提取数字区域
    digit_regions = []
    
    for contour in contours:
        # 计算轮廓面积
        area = cv2.contourArea(contour)
        
        # 过滤小区域
        if area < min_area:
            continue
        
        # 获取边界框
        x, y, w, h = cv2.boundingRect(contour)
        
        # 添加填充
        x_padded = max(0, x - padding)
        y_padded = max(0, y - padding)
        w_padded = min(gray.shape[1] - x_padded, w + 2 * padding)
        h_padded = min(gray.shape[0] - y_padded, h + 2 * padding)
        
        # 提取区域
        digit_region = binary[y_padded:y_padded+h_padded, x_padded:x_padded+w_padded]
        
        # 添加到结果列表
        digit_regions.append((digit_region, (x, y, w, h)))
    
    # 按照x坐标排序（从左到右）
    digit_regions.sort(key=lambda x: x[1][0])
    
    return digit_regions


def normalize_digit(digit_image: np.ndarray, target_size: Tuple[int, int] = (28, 28)) -> np.ndarray:
    """
    归一化数字图像
    
    Args:
        digit_image: 输入数字图像
        target_size: 目标大小
        
    Returns:
        归一化后的图像
    """
    # 确保图像是二值的
    if len(digit_image.shape) > 2:
        gray = cv2.cvtColor(digit_image, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        _, binary = cv2.threshold(digit_image, 127, 255, cv2.THRESH_BINARY)
    
    # 查找非零区域
    coords = cv2.findNonZero(binary)
    
    if coords is None:
        # 如果没有非零区域，返回空白图像
        return np.zeros(target_size, dtype=np.float32)
    
    # 获取边界框
    x, y, w, h = cv2.boundingRect(coords)
    
    # 提取数字区域
    roi = binary[y:y+h, x:x+w]
    
    # 计算长宽比
    aspect_ratio = h / w
    
    # 计算新的尺寸，保持长宽比
    if aspect_ratio > 1:
        # 高度大于宽度
        new_h = target_size[0] - 4  # 留出边距
        new_w = int(new_h / aspect_ratio)
    else:
        # 宽度大于或等于高度
        new_w = target_size[1] - 4  # 留出边距
        new_h = int(new_w * aspect_ratio)
    
    # 调整大小
    resized = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    # 创建目标大小的空白图像
    normalized = np.zeros(target_size, dtype=np.uint8)
    
    # 计算居中位置
    x_offset = (target_size[1] - new_w) // 2
    y_offset = (target_size[0] - new_h) // 2
    
    # 将调整大小后的图像放在中心
    normalized[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    # 归一化到[0, 1]
    normalized = normalized.astype(np.float32) / 255.0
    
    return normalized


def augment_data(images: List[np.ndarray], labels: List[int], 
                num_augmentations: int = 5) -> Tuple[List[np.ndarray], List[int]]:
    """
    数据增强
    
    Args:
        images: 图像列表
        labels: 标签列表
        num_augmentations: 每个图像生成的增强样本数量
        
    Returns:
        (增强后的图像列表, 增强后的标签列表)
    """
    augmented_images = []
    augmented_labels = []
    
    for image, label in zip(images, labels):
        # 添加原始图像
        augmented_images.append(image)
        augmented_labels.append(label)
        
        # 生成增强样本
        for _ in range(num_augmentations):
            # 随机旋转
            angle = np.random.uniform(-15, 15)
            rows, cols = image.shape
            rotation_matrix = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
            rotated = cv2.warpAffine(image, rotation_matrix, (cols, rows))
            
            # 随机平移
            tx, ty = np.random.uniform(-2, 2, 2)
            translation_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
            translated = cv2.warpAffine(rotated, translation_matrix, (cols, rows))
            
            # 随机缩放
            scale = np.random.uniform(0.9, 1.1)
            scaled = cv2.resize(translated, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            
            # 确保大小一致
            if scaled.shape[0] != rows or scaled.shape[1] != cols:
                scaled = cv2.resize(scaled, (cols, rows), interpolation=cv2.INTER_LINEAR)
            
            # 添加到增强列表
            augmented_images.append(scaled)
            augmented_labels.append(label)
    
    return augmented_images, augmented_labels
