"""
傅里叶变换模块
"""
import cv2
import numpy as np
import math
from typing import Tuple, Optional, Union, List


def get_optimal_dft_size(size: int) -> int:
    """
    获取最优的DFT尺寸（接近2的幂次方）

    Args:
        size: 原始尺寸

    Returns:
        最优DFT尺寸
    """
    return cv2.getOptimalDFTSize(size)


def pad_image_for_dft(image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    将图像填充到最优DFT尺寸

    Args:
        image: 输入图像

    Returns:
        (填充后的图像, 原始尺寸)
    """
    rows, cols = image.shape[:2]
    optimal_rows = get_optimal_dft_size(rows)
    optimal_cols = get_optimal_dft_size(cols)

    # 如果已经是最优尺寸，则不需要填充
    if rows == optimal_rows and cols == optimal_cols:
        return image, (rows, cols)

    # 创建填充后的图像
    padded = cv2.copyMakeBorder(
        image,
        0, optimal_rows - rows,
        0, optimal_cols - cols,
        cv2.BORDER_CONSTANT,
        value=0
    )

    return padded, (rows, cols)


def fft_transform(image: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, Tuple[int, int]]]:
    """
    对图像进行傅里叶变换

    Args:
        image: 输入图像（灰度）

    Returns:
        (频谱图像, (复数频域数据, 原始尺寸))
    """
    # 确保图像是灰度的
    if len(image.shape) > 2:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    # 将图像填充到最优DFT尺寸
    padded_img, original_size = pad_image_for_dft(gray)

    # 将图像转换为浮点型
    float_image = padded_img.astype(np.float32)

    # 执行傅里叶变换 (使用DFT_COMPLEX_OUTPUT获取复数输出)
    dft = cv2.dft(float_image, flags=cv2.DFT_COMPLEX_OUTPUT)

    # 将零频率分量移到中心
    dft_shift = np.fft.fftshift(dft)

    # 计算幅度谱
    magnitude_spectrum = cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1])

    # 对数变换以便于可视化 (使用log1p避免log(0)问题)
    magnitude_spectrum = np.log1p(magnitude_spectrum)

    # 归一化到[0, 255]
    magnitude_spectrum_normalized = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)

    # 返回频谱图像和包含原始尺寸信息的元组
    return magnitude_spectrum_normalized.astype(np.uint8), (dft_shift, original_size)


def ifft_transform(dft_data: Union[np.ndarray, Tuple[np.ndarray, Tuple[int, int]]]) -> np.ndarray:
    """
    执行逆傅里叶变换

    Args:
        dft_data: 移位后的复数频域数据，可以是单独的数组或包含原始尺寸的元组

    Returns:
        重建的空域图像
    """
    # 解析输入参数
    if isinstance(dft_data, tuple):
        dft_shift, original_size = dft_data
    else:
        dft_shift = dft_data
        original_size = None

    # 将零频率分量移回原位
    dft = np.fft.ifftshift(dft_shift)

    # 执行逆傅里叶变换
    img_back = cv2.idft(dft)

    # 计算幅度
    img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

    # 如果存在原始尺寸信息，则裁剪回原始尺寸
    if original_size is not None:
        rows, cols = original_size
        img_back = img_back[:rows, :cols]

    # 归一化到[0, 255]
    img_back_normalized = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)

    # 确保没有无效值（NaN或Inf）
    img_back_normalized = np.nan_to_num(img_back_normalized, nan=0, posinf=255, neginf=0)

    return img_back_normalized.astype(np.uint8)


def create_frequency_filter(shape: Tuple[int, int], filter_type: str,
                           d0: float, n: int = 1) -> np.ndarray:
    """
    创建频域滤波器

    Args:
        shape: 滤波器形状 (height, width)
        filter_type: 滤波器类型，可选'ideal_lowpass', 'ideal_highpass',
                    'butterworth_lowpass', 'butterworth_highpass',
                    'gaussian_lowpass', 'gaussian_highpass'
        d0: 截止频率
        n: Butterworth滤波器的阶数

    Returns:
        频域滤波器
    """
    # 确保使用最优DFT尺寸
    rows, cols = shape
    optimal_rows = get_optimal_dft_size(rows)
    optimal_cols = get_optimal_dft_size(cols)

    # 如果需要，调整形状
    if rows != optimal_rows or cols != optimal_cols:
        rows, cols = optimal_rows, optimal_cols

    crow, ccol = rows // 2, cols // 2

    # 创建网格 (使用更高效的方式)
    y, x = np.ogrid[:rows, :cols]
    y = y - crow
    x = x - ccol

    # 计算到中心的距离 (避免使用meshgrid以节省内存)
    d = np.sqrt(y*y + x*x)

    # 创建滤波器 (使用float32以节省内存)
    mask = np.zeros((rows, cols), dtype=np.float32)

    # 创建滤波器
    if filter_type == 'ideal_lowpass':
        mask = np.where(d <= d0, 1.0, 0.0).astype(np.float32)

    elif filter_type == 'ideal_highpass':
        mask = np.where(d > d0, 1.0, 0.0).astype(np.float32)

    elif filter_type == 'butterworth_lowpass':
        mask = (1.0 / (1.0 + np.power(d / max(d0, 0.1), 2 * n))).astype(np.float32)

    elif filter_type == 'butterworth_highpass':
        # 避免除零错误，同时保持数值稳定性
        d_safe = np.maximum(d, 0.1)  # 避免除以接近零的值
        d0_safe = max(d0, 0.1)       # 确保d0不为零
        mask = (1.0 / (1.0 + np.power(d0_safe / d_safe, 2 * n))).astype(np.float32)

    elif filter_type == 'gaussian_lowpass':
        mask = np.exp(-(d*d) / (2 * d0*d0)).astype(np.float32)

    elif filter_type == 'gaussian_highpass':
        mask = (1.0 - np.exp(-(d*d) / (2 * d0*d0))).astype(np.float32)

    else:
        raise ValueError(f"不支持的滤波器类型: {filter_type}")

    return mask


def apply_frequency_filter(image: np.ndarray, filter_mask: np.ndarray) -> np.ndarray:
    """
    应用频域滤波器

    Args:
        image: 输入图像（灰度）
        filter_mask: 频域滤波器掩码

    Returns:
        滤波后的图像
    """
    try:
        # 确保图像是灰度的
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # 将图像填充到最优DFT尺寸
        padded_img, original_size = pad_image_for_dft(gray)

        # 将图像转换为浮点型
        float_image = padded_img.astype(np.float32)

        # 执行傅里叶变换
        dft = cv2.dft(float_image, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        # 确保滤波器掩码与图像尺寸匹配
        if filter_mask.shape[:2] != dft_shift.shape[:2]:
            # 调整滤波器掩码尺寸
            filter_mask = cv2.resize(filter_mask, (dft_shift.shape[1], dft_shift.shape[0]))

        # 扩展滤波器掩码以适应复数数据
        if len(filter_mask.shape) == 2:
            filter_mask = filter_mask[:, :, np.newaxis]
            filter_mask = np.repeat(filter_mask, 2, axis=2)

        # 应用滤波器
        fshift = dft_shift * filter_mask

        # 执行逆傅里叶变换
        f_ishift = np.fft.ifftshift(fshift)
        img_back = cv2.idft(f_ishift)
        img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

        # 裁剪回原始尺寸
        rows, cols = original_size
        img_back = img_back[:rows, :cols]

        # 处理可能的无效值
        img_back = np.nan_to_num(img_back, nan=0, posinf=255, neginf=0)

        # 归一化到[0, 255]
        img_back_normalized = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)

        # 再次确保没有无效值
        img_back_normalized = np.nan_to_num(img_back_normalized, nan=0, posinf=255, neginf=0)

        return img_back_normalized.astype(np.uint8)

    except cv2.error as e:
        # 捕获OpenCV错误
        raise RuntimeError(f"OpenCV错误: {str(e)}")

    except MemoryError:
        # 捕获内存错误
        raise RuntimeError("内存不足，无法完成操作。请尝试处理较小的图像。")

    except Exception as e:
        # 捕获其他错误
        raise RuntimeError(f"应用频域滤波器时出错: {str(e)}")


def create_homomorphic_filter(shape: Tuple[int, int], d0: float = 30,
                            gamma_low: float = 0.5, gamma_high: float = 2.0,
                            c: float = 1.0) -> np.ndarray:
    """
    创建同态滤波器

    Args:
        shape: 滤波器形状 (height, width)
        d0: 截止频率
        gamma_low: 低频增益
        gamma_high: 高频增益
        c: 锐化参数

    Returns:
        同态滤波器掩码
    """
    # 确保使用最优DFT尺寸
    rows, cols = shape
    optimal_rows = get_optimal_dft_size(rows)
    optimal_cols = get_optimal_dft_size(cols)

    # 如果需要，调整形状
    if rows != optimal_rows or cols != optimal_cols:
        rows, cols = optimal_rows, optimal_cols

    crow, ccol = rows // 2, cols // 2

    # 创建网格 (使用更高效的方式)
    y, x = np.ogrid[:rows, :cols]
    y = y - crow
    x = x - ccol

    # 计算到中心的距离 (避免使用meshgrid以节省内存)
    d = np.sqrt(y*y + x*x)

    # 确保d0有效
    d0 = max(d0, 0.1)

    # 创建同态滤波器
    h = (gamma_high - gamma_low) * (1.0 - np.exp(-c * (d*d) / (d0*d0))) + gamma_low

    return h.astype(np.float32)


def homomorphic_filter(image: np.ndarray, d0: float = 30,
                      gamma_low: float = 0.5, gamma_high: float = 2.0,
                      c: float = 1.0) -> np.ndarray:
    """
    同态滤波（用于光照均衡化）

    Args:
        image: 输入图像（灰度）
        d0: 截止频率
        gamma_low: 低频增益
        gamma_high: 高频增益
        c: 锐化参数

    Returns:
        滤波后的图像
    """
    try:
        # 确保图像是灰度的
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # 将图像填充到最优DFT尺寸
        padded_img, original_size = pad_image_for_dft(gray)

        # 避免对数变换中的零值
        padded_img = np.maximum(padded_img, 1.0)

        # 对数变换
        log_image = np.log1p(padded_img.astype(np.float32))

        # 执行傅里叶变换
        dft = cv2.dft(log_image, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        # 创建同态滤波器
        h = create_homomorphic_filter(padded_img.shape, d0, gamma_low, gamma_high, c)

        # 扩展滤波器掩码以适应复数数据
        h = h[:, :, np.newaxis]
        h = np.repeat(h, 2, axis=2)

        # 应用滤波器
        fshift = dft_shift * h

        # 执行逆傅里叶变换
        f_ishift = np.fft.ifftshift(fshift)
        img_back = cv2.idft(f_ishift)
        img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

        # 指数变换（逆对数）
        exp_image = np.expm1(img_back)

        # 裁剪回原始尺寸
        rows, cols = original_size
        exp_image = exp_image[:rows, :cols]

        # 处理可能的无效值
        exp_image = np.nan_to_num(exp_image, nan=0, posinf=255, neginf=0)

        # 归一化到[0, 255]
        result = cv2.normalize(exp_image, None, 0, 255, cv2.NORM_MINMAX)

        # 再次确保没有无效值
        result = np.nan_to_num(result, nan=0, posinf=255, neginf=0)

        return result.astype(np.uint8)

    except cv2.error as e:
        # 捕获OpenCV错误
        raise RuntimeError(f"OpenCV错误: {str(e)}")

    except MemoryError:
        # 捕获内存错误
        raise RuntimeError("内存不足，无法完成操作。请尝试处理较小的图像。")

    except Exception as e:
        # 捕获其他错误
        raise RuntimeError(f"应用同态滤波器时出错: {str(e)}")


def create_bandpass_filter(shape: Tuple[int, int], d_low: float, d_high: float,
                         filter_type: str = 'butterworth', n: int = 1) -> np.ndarray:
    """
    创建带通滤波器掩码

    Args:
        shape: 滤波器形状 (height, width)
        d_low: 低截止频率
        d_high: 高截止频率
        filter_type: 滤波器类型，可选'ideal', 'butterworth', 'gaussian'
        n: Butterworth滤波器的阶数

    Returns:
        带通滤波器掩码
    """
    # 确保使用最优DFT尺寸
    rows, cols = shape
    optimal_rows = get_optimal_dft_size(rows)
    optimal_cols = get_optimal_dft_size(cols)

    # 如果需要，调整形状
    if rows != optimal_rows or cols != optimal_cols:
        rows, cols = optimal_rows, optimal_cols

    crow, ccol = rows // 2, cols // 2

    # 创建网格 (使用更高效的方式)
    y, x = np.ogrid[:rows, :cols]
    y = y - crow
    x = x - ccol

    # 计算到中心的距离 (避免使用meshgrid以节省内存)
    d = np.sqrt(y*y + x*x)

    # 确保d_low和d_high有效
    d_low = max(d_low, 0.1)
    d_high = max(d_high, d_low + 0.1)

    # 创建滤波器
    if filter_type == 'ideal':
        mask = ((d >= d_low) & (d <= d_high)).astype(np.float32)

    elif filter_type == 'butterworth':
        # 使用更稳定的公式
        d_safe = np.maximum(d, 0.1)  # 避免除以接近零的值
        mask_low = 1.0 / (1.0 + np.power(d_low / d_safe, 2 * n))
        mask_high = 1.0 / (1.0 + np.power(d_safe / d_high, 2 * n))
        mask = (mask_low * mask_high).astype(np.float32)

    elif filter_type == 'gaussian':
        # 使用更稳定的公式
        d_low_safe = max(d_low, 0.1)
        d_high_safe = max(d_high, 0.1)
        mask_low = 1.0 - np.exp(-(d*d) / (2 * d_low_safe*d_low_safe))
        mask_high = np.exp(-(d*d) / (2 * d_high_safe*d_high_safe))
        mask = (mask_low * mask_high).astype(np.float32)

    else:
        raise ValueError(f"不支持的滤波器类型: {filter_type}")

    return mask


def bandpass_filter(image: np.ndarray, d_low: float, d_high: float,
                   filter_type: str = 'butterworth', n: int = 1) -> np.ndarray:
    """
    带通滤波器

    Args:
        image: 输入图像（灰度）
        d_low: 低截止频率
        d_high: 高截止频率
        filter_type: 滤波器类型，可选'ideal', 'butterworth', 'gaussian'
        n: Butterworth滤波器的阶数

    Returns:
        滤波后的图像
    """
    try:
        # 确保图像是灰度的
        if len(image.shape) > 2:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # 将图像填充到最优DFT尺寸
        padded_img, original_size = pad_image_for_dft(gray)

        # 创建带通滤波器
        filter_mask = create_bandpass_filter(padded_img.shape, d_low, d_high, filter_type, n)

        # 将图像转换为浮点型
        float_image = padded_img.astype(np.float32)

        # 执行傅里叶变换
        dft = cv2.dft(float_image, flags=cv2.DFT_COMPLEX_OUTPUT)
        dft_shift = np.fft.fftshift(dft)

        # 扩展滤波器掩码以适应复数数据
        filter_mask = filter_mask[:, :, np.newaxis]
        filter_mask = np.repeat(filter_mask, 2, axis=2)

        # 应用滤波器
        fshift = dft_shift * filter_mask

        # 执行逆傅里叶变换
        f_ishift = np.fft.ifftshift(fshift)
        img_back = cv2.idft(f_ishift)
        img_back = cv2.magnitude(img_back[:, :, 0], img_back[:, :, 1])

        # 裁剪回原始尺寸
        rows, cols = original_size
        img_back = img_back[:rows, :cols]

        # 处理可能的无效值
        img_back = np.nan_to_num(img_back, nan=0, posinf=255, neginf=0)

        # 归一化到[0, 255]
        result = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)

        # 再次确保没有无效值
        result = np.nan_to_num(result, nan=0, posinf=255, neginf=0)

        return result.astype(np.uint8)

    except cv2.error as e:
        # 捕获OpenCV错误
        raise RuntimeError(f"OpenCV错误: {str(e)}")

    except MemoryError:
        # 捕获内存错误
        raise RuntimeError("内存不足，无法完成操作。请尝试处理较小的图像。")

    except Exception as e:
        # 捕获其他错误
        raise RuntimeError(f"应用带通滤波器时出错: {str(e)}")
