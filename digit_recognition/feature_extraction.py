"""
特征提取模块
"""
import cv2
import numpy as np
from typing import List, Tuple, Optional
from skimage.feature import hog


def extract_hog_features(image: np.ndarray, orientations: int = 9,
                        pixels_per_cell: Tuple[int, int] = (8, 8),
                        cells_per_block: Tuple[int, int] = (2, 2)) -> np.ndarray:
    """
    提取HOG特征
    
    Args:
        image: 输入图像
        orientations: 方向数量
        pixels_per_cell: 每个单元格的像素数
        cells_per_block: 每个块的单元格数
        
    Returns:
        HOG特征向量
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 提取HOG特征
    features = hog(gray, orientations=orientations,
                  pixels_per_cell=pixels_per_cell,
                  cells_per_block=cells_per_block,
                  block_norm='L2-Hys',
                  visualize=False)
    
    return features


def extract_histogram_features(image: np.ndarray, bins: int = 16) -> np.ndarray:
    """
    提取直方图特征
    
    Args:
        image: 输入图像
        bins: 直方图的柱数
        
    Returns:
        直方图特征向量
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 计算直方图
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 1])
    
    # 归一化
    hist = cv2.normalize(hist, hist).flatten()
    
    return hist


def extract_zoning_features(image: np.ndarray, zones: Tuple[int, int] = (4, 4)) -> np.ndarray:
    """
    提取分区特征
    
    Args:
        image: 输入图像
        zones: 分区数量 (rows, cols)
        
    Returns:
        分区特征向量
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 获取图像尺寸
    height, width = gray.shape
    
    # 计算每个区域的大小
    zone_height = height // zones[0]
    zone_width = width // zones[1]
    
    # 初始化特征向量
    features = []
    
    # 遍历每个区域
    for i in range(zones[0]):
        for j in range(zones[1]):
            # 提取区域
            zone = gray[i*zone_height:(i+1)*zone_height, j*zone_width:(j+1)*zone_width]
            
            # 计算区域特征（像素密度）
            feature = np.sum(zone) / (zone_height * zone_width)
            
            # 添加到特征向量
            features.append(feature)
    
    return np.array(features)


def extract_contour_features(image: np.ndarray, num_points: int = 20) -> np.ndarray:
    """
    提取轮廓特征
    
    Args:
        image: 输入图像
        num_points: 轮廓点数量
        
    Returns:
        轮廓特征向量
    """
    # 确保图像是二值的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 二值化
    _, binary = cv2.threshold(gray, 0.5, 1, cv2.THRESH_BINARY)
    binary = (binary * 255).astype(np.uint8)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        # 如果没有找到轮廓，返回零向量
        return np.zeros(num_points * 2)
    
    # 找到最大轮廓
    max_contour = max(contours, key=cv2.contourArea)
    
    # 简化轮廓
    epsilon = 0.01 * cv2.arcLength(max_contour, True)
    approx = cv2.approxPolyDP(max_contour, epsilon, True)
    
    # 重采样轮廓点
    if len(approx) > num_points:
        # 如果点太多，进行降采样
        indices = np.linspace(0, len(approx) - 1, num_points, dtype=np.int32)
        approx = approx[indices]
    elif len(approx) < num_points:
        # 如果点太少，进行插值
        # 首先将轮廓转换为闭合曲线
        approx = np.vstack([approx, approx[0]])
        
        # 计算累积弧长
        arc_lengths = np.zeros(len(approx))
        for i in range(1, len(approx)):
            arc_lengths[i] = arc_lengths[i-1] + np.linalg.norm(approx[i] - approx[i-1])
        
        # 均匀采样
        new_points = []
        for i in range(num_points):
            target_length = i * arc_lengths[-1] / (num_points - 1)
            idx = np.searchsorted(arc_lengths, target_length)
            if idx == 0:
                new_points.append(approx[0])
            else:
                # 线性插值
                t = (target_length - arc_lengths[idx-1]) / (arc_lengths[idx] - arc_lengths[idx-1])
                point = (1 - t) * approx[idx-1] + t * approx[idx]
                new_points.append(point)
        
        approx = np.array(new_points, dtype=np.float32)
    
    # 归一化轮廓
    center = np.mean(approx, axis=0)
    approx = approx - center
    
    # 计算最大距离用于缩放
    max_dist = np.max(np.linalg.norm(approx, axis=1))
    if max_dist > 0:
        approx = approx / max_dist
    
    # 展平为特征向量
    features = approx.flatten()
    
    return features


def extract_moment_features(image: np.ndarray) -> np.ndarray:
    """
    提取矩特征
    
    Args:
        image: 输入图像
        
    Returns:
        矩特征向量
    """
    # 确保图像是二值的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()
    
    # 二值化
    _, binary = cv2.threshold(gray, 0.5, 1, cv2.THRESH_BINARY)
    binary = (binary * 255).astype(np.uint8)
    
    # 计算矩
    moments = cv2.moments(binary)
    
    # 提取Hu矩（旋转、缩放和平移不变性）
    hu_moments = cv2.HuMoments(moments)
    
    # 对Hu矩取对数变换
    for i in range(len(hu_moments)):
        if hu_moments[i] != 0:
            hu_moments[i] = -np.sign(hu_moments[i]) * np.log10(abs(hu_moments[i]))
    
    # 展平为特征向量
    features = hu_moments.flatten()
    
    # 添加一些基本矩作为特征
    basic_moments = np.array([
        moments['m00'],  # 面积
        moments['m10'] / moments['m00'] if moments['m00'] != 0 else 0,  # x质心
        moments['m01'] / moments['m00'] if moments['m00'] != 0 else 0,  # y质心
    ])
    
    # 合并特征
    features = np.concatenate([features, basic_moments])
    
    return features


def combine_features(feature_list: List[np.ndarray]) -> np.ndarray:
    """
    组合多个特征向量
    
    Args:
        feature_list: 特征向量列表
        
    Returns:
        组合后的特征向量
    """
    return np.concatenate(feature_list)
