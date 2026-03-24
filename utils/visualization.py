"""
图像可视化相关的工具函数
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Tuple, List, Union
import cv2

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
def show_image(image: np.ndarray, title: str = "Image", 
              cmap: Optional[str] = None, figsize: Tuple[int, int] = (8, 6)) -> None:
    """
    显示图像
    
    Args:
        image: 输入图像
        title: 图像标题
        cmap: 颜色映射，灰度图像默认为'gray'
        figsize: 图像大小
    """
    plt.figure(figsize=figsize)
    
    # 如果是灰度图像且未指定cmap，则使用'gray'
    if len(image.shape) == 2 and cmap is None:
        cmap = 'gray'
    
    plt.imshow(image, cmap=cmap)
    plt.title(title)
    plt.axis('on')
    plt.tight_layout()
    plt.show()


def show_images(images: List[np.ndarray], titles: List[str] = None, 
               cmaps: List[Optional[str]] = None, figsize: Tuple[int, int] = (15, 10),
               rows: Optional[int] = None, cols: Optional[int] = None) -> None:
    """
    显示多张图像
    
    Args:
        images: 图像列表
        titles: 标题列表，如果为None则不显示标题
        cmaps: 颜色映射列表，如果为None则自动选择
        figsize: 图像大小
        rows: 行数，如果为None则自动计算
        cols: 列数，如果为None则自动计算
    """
    n_images = len(images)
    
    if titles is None:
        titles = [f"Image {i+1}" for i in range(n_images)]
    
    if cmaps is None:
        cmaps = [None] * n_images
    
    # 计算行列数
    if rows is None and cols is None:
        cols = min(3, n_images)
        rows = (n_images + cols - 1) // cols
    elif rows is None:
        rows = (n_images + cols - 1) // cols
    elif cols is None:
        cols = (n_images + rows - 1) // rows
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    # 确保axes是二维数组
    if rows == 1 and cols == 1:
        axes = np.array([[axes]])
    elif rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(rows):
        for j in range(cols):
            idx = i * cols + j
            if idx < n_images:
                image = images[idx]
                title = titles[idx]
                cmap = cmaps[idx]
                
                # 如果是灰度图像且未指定cmap，则使用'gray'
                if len(image.shape) == 2 and cmap is None:
                    cmap = 'gray'
                
                axes[i, j].imshow(image, cmap=cmap)
                axes[i, j].set_title(title)
                axes[i, j].axis('on')
            else:
                # 隐藏多余的子图
                axes[i, j].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_histogram(image: np.ndarray, title: str = "Histogram", 
                  bins: int = 256, figsize: Tuple[int, int] = (10, 6),
                  color: Union[str, Tuple[str, str, str]] = None) -> None:
    """
    绘制图像直方图
    
    Args:
        image: 输入图像
        title: 图表标题
        bins: 直方图的柱数
        figsize: 图像大小
        color: 颜色，如果是彩色图像，可以是RGB通道的颜色元组
    """
    plt.figure(figsize=figsize)
    
    # 灰度图像
    if len(image.shape) == 2:
        plt.hist(image.ravel(), bins=bins, color='gray', alpha=0.7)
        plt.title(f"{title} - Grayscale")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
    
    # 彩色图像
    elif len(image.shape) == 3 and image.shape[2] == 3:
        colors = color if color else ('r', 'g', 'b')
        channels = cv2.split(image)
        
        for i, (channel, color) in enumerate(zip(channels, colors)):
            plt.hist(channel.ravel(), bins=bins, color=color, alpha=0.5, 
                    label=f"Channel {i}")
        
        plt.title(f"{title} - RGB Channels")
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.legend()
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_image_comparison(original: np.ndarray, processed: np.ndarray, 
                         titles: Tuple[str, str] = ("Original", "Processed"),
                         figsize: Tuple[int, int] = (12, 6),
                         cmaps: Tuple[Optional[str], Optional[str]] = (None, None)) -> None:
    """
    比较原始图像和处理后的图像
    
    Args:
        original: 原始图像
        processed: 处理后的图像
        titles: 图像标题元组
        figsize: 图像大小
        cmaps: 颜色映射元组
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 设置原始图像
    if len(original.shape) == 2 and cmaps[0] is None:
        cmap1 = 'gray'
    else:
        cmap1 = cmaps[0]
    
    axes[0].imshow(original, cmap=cmap1)
    axes[0].set_title(titles[0])
    axes[0].axis('on')
    
    # 设置处理后的图像
    if len(processed.shape) == 2 and cmaps[1] is None:
        cmap2 = 'gray'
    else:
        cmap2 = cmaps[1]
    
    axes[1].imshow(processed, cmap=cmap2)
    axes[1].set_title(titles[1])
    axes[1].axis('on')
    
    plt.tight_layout()
    plt.show()


def plot_3d_surface(image: np.ndarray, title: str = "3D Surface Plot", 
                   figsize: Tuple[int, int] = (10, 8), 
                   cmap: str = 'viridis', sample_step: int = 1) -> None:
    """
    绘制图像的3D表面图
    
    Args:
        image: 输入图像（灰度）
        title: 图表标题
        figsize: 图像大小
        cmap: 颜色映射
        sample_step: 采样步长，用于减少数据点
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    # 确保图像是灰度的
    if len(image.shape) > 2:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # 创建坐标网格
    x = np.arange(0, image.shape[1], sample_step)
    y = np.arange(0, image.shape[0], sample_step)
    X, Y = np.meshgrid(x, y)
    
    # 采样图像数据
    Z = image[::sample_step, ::sample_step]
    
    # 创建3D图
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制表面
    surf = ax.plot_surface(X, Y, Z, cmap=cmap, linewidth=0, antialiased=True)
    
    ax.set_title(title)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Pixel Value')
    
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    
    plt.tight_layout()
    plt.show()
