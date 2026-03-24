"""
基本操作选项卡模块
"""
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                           QSlider, QComboBox, QGroupBox, QFormLayout, QSpinBox,
                           QDoubleSpinBox, QCheckBox, QMessageBox, QFileDialog)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

from basic_operations.image_operations import (
    convert_to_grayscale,
    split_channels,
    merge_channels,
    adjust_brightness,
    adjust_contrast,
    flip_image,
    add_noise,
    calculate_histogram,
    gamma_correction
)
from utils.visualization import plot_histogram


class BasicOperationsTab(QWidget):
    """基本操作选项卡类"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # 保存对主窗口的引用
        self.main_window = parent
        
        # 初始化UI
        self.init_ui()
    
    def init_ui(self):
        """初始化UI"""
        # 创建主布局
        main_layout = QVBoxLayout(self)
        
        # 创建基本操作组
        basic_group = QGroupBox("基本操作")
        basic_layout = QVBoxLayout(basic_group)
        
        # 创建按钮布局
        buttons_layout = QHBoxLayout()
        
        # 灰度转换按钮
        self.grayscale_btn = QPushButton("转换为灰度图")
        self.grayscale_btn.clicked.connect(self.on_grayscale)
        buttons_layout.addWidget(self.grayscale_btn)
        
        # 通道分离按钮
        self.split_channels_btn = QPushButton("通道分离")
        self.split_channels_btn.clicked.connect(self.on_split_channels)
        buttons_layout.addWidget(self.split_channels_btn)
        
        # 显示直方图按钮
        self.histogram_btn = QPushButton("显示直方图")
        self.histogram_btn.clicked.connect(self.on_show_histogram)
        buttons_layout.addWidget(self.histogram_btn)
        
        # 添加按钮布局到基本操作组
        basic_layout.addLayout(buttons_layout)
        
        # 创建亮度对比度组
        brightness_contrast_group = QGroupBox("亮度和对比度")
        brightness_contrast_layout = QFormLayout(brightness_contrast_group)
        
        # 亮度滑块
        self.brightness_slider = QSlider(Qt.Horizontal)
        self.brightness_slider.setRange(0, 200)
        self.brightness_slider.setValue(100)
        self.brightness_slider.setTickPosition(QSlider.TicksBelow)
        self.brightness_slider.setTickInterval(10)
        self.brightness_slider.valueChanged.connect(self.on_brightness_contrast_changed)
        brightness_contrast_layout.addRow("亮度:", self.brightness_slider)
        
        # 对比度滑块
        self.contrast_slider = QSlider(Qt.Horizontal)
        self.contrast_slider.setRange(0, 200)
        self.contrast_slider.setValue(100)
        self.contrast_slider.setTickPosition(QSlider.TicksBelow)
        self.contrast_slider.setTickInterval(10)
        self.contrast_slider.valueChanged.connect(self.on_brightness_contrast_changed)
        brightness_contrast_layout.addRow("对比度:", self.contrast_slider)
        
        # 应用亮度对比度按钮
        self.apply_brightness_contrast_btn = QPushButton("应用")
        self.apply_brightness_contrast_btn.clicked.connect(self.on_apply_brightness_contrast)
        brightness_contrast_layout.addRow("", self.apply_brightness_contrast_btn)
        
        # 创建翻转组
        flip_group = QGroupBox("图像翻转")
        flip_layout = QVBoxLayout(flip_group)
        
        # 翻转类型下拉框
        self.flip_combo = QComboBox()
        self.flip_combo.addItem("水平翻转", 1)
        self.flip_combo.addItem("垂直翻转", 0)
        self.flip_combo.addItem("水平和垂直翻转", -1)
        flip_layout.addWidget(self.flip_combo)
        
        # 应用翻转按钮
        self.apply_flip_btn = QPushButton("应用翻转")
        self.apply_flip_btn.clicked.connect(self.on_apply_flip)
        flip_layout.addWidget(self.apply_flip_btn)
        
        # 创建噪声组
        noise_group = QGroupBox("添加噪声")
        noise_layout = QFormLayout(noise_group)
        
        # 噪声类型下拉框
        self.noise_combo = QComboBox()
        self.noise_combo.addItem("高斯噪声", "gaussian")
        self.noise_combo.addItem("椒盐噪声", "salt_pepper")
        noise_layout.addRow("噪声类型:", self.noise_combo)
        
        # 噪声参数
        self.noise_param_spin = QDoubleSpinBox()
        self.noise_param_spin.setRange(0.001, 1.0)
        self.noise_param_spin.setValue(0.01)
        self.noise_param_spin.setSingleStep(0.01)
        noise_layout.addRow("噪声参数:", self.noise_param_spin)
        
        # 应用噪声按钮
        self.apply_noise_btn = QPushButton("添加噪声")
        self.apply_noise_btn.clicked.connect(self.on_apply_noise)
        noise_layout.addRow("", self.apply_noise_btn)
        
        # 创建伽马校正组
        gamma_group = QGroupBox("伽马校正")
        gamma_layout = QFormLayout(gamma_group)
        
        # 伽马值
        self.gamma_spin = QDoubleSpinBox()
        self.gamma_spin.setRange(0.1, 5.0)
        self.gamma_spin.setValue(1.0)
        self.gamma_spin.setSingleStep(0.1)
        gamma_layout.addRow("伽马值:", self.gamma_spin)
        
        # 应用伽马校正按钮
        self.apply_gamma_btn = QPushButton("应用伽马校正")
        self.apply_gamma_btn.clicked.connect(self.on_apply_gamma)
        gamma_layout.addRow("", self.apply_gamma_btn)
        
        # 添加所有组到主布局
        main_layout.addWidget(basic_group)
        main_layout.addWidget(brightness_contrast_group)
        main_layout.addWidget(flip_group)
        main_layout.addWidget(noise_group)
        main_layout.addWidget(gamma_group)
        
        # 添加弹性空间
        main_layout.addStretch(1)
    
    def on_grayscale(self):
        """转换为灰度图"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 转换为灰度图
        gray_image = convert_to_grayscale(self.main_window.current_image)
        
        # 更新图像
        self.main_window.update_image(gray_image)
    
    def on_split_channels(self):
        """通道分离"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 检查是否是彩色图像
        if len(self.main_window.current_image.shape) != 3 or self.main_window.current_image.shape[2] != 3:
            QMessageBox.warning(self, "警告", "只能对彩色图像进行通道分离")
            return
        
        # 分离通道
        r_channel, g_channel, b_channel = split_channels(self.main_window.current_image)
        
        # 创建通道图像
        r_image = np.zeros_like(self.main_window.current_image)
        r_image[:, :, 0] = r_channel
        
        g_image = np.zeros_like(self.main_window.current_image)
        g_image[:, :, 1] = g_channel
        
        b_image = np.zeros_like(self.main_window.current_image)
        b_image[:, :, 2] = b_channel
        
        # 显示通道图像
        from utils.visualization import show_images
        show_images([r_image, g_image, b_image], 
                   titles=["R通道", "G通道", "B通道"])
    
    def on_show_histogram(self):
        """显示直方图"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 显示直方图
        plot_histogram(self.main_window.current_image, title="图像直方图")
    
    def on_brightness_contrast_changed(self):
        """亮度对比度滑块值改变"""
        # 更新状态栏
        brightness = self.brightness_slider.value()
        contrast = self.contrast_slider.value()
        self.main_window.statusBar().showMessage(f"亮度: {brightness}%, 对比度: {contrast}%")
    
    def on_apply_brightness_contrast(self):
        """应用亮度和对比度调整"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取亮度和对比度值
        brightness_factor = self.brightness_slider.value() / 100.0
        contrast_factor = self.contrast_slider.value() / 100.0
        
        # 应用亮度调整
        image = adjust_brightness(self.main_window.current_image, brightness_factor)
        
        # 应用对比度调整
        image = adjust_contrast(image, contrast_factor)
        
        # 更新图像
        self.main_window.update_image(image)
    
    def on_apply_flip(self):
        """应用图像翻转"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取翻转类型
        flip_code = self.flip_combo.currentData()
        
        # 应用翻转
        flipped_image = flip_image(self.main_window.current_image, flip_code)
        
        # 更新图像
        self.main_window.update_image(flipped_image)
    
    def on_apply_noise(self):
        """应用噪声"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取噪声类型和参数
        noise_type = self.noise_combo.currentData()
        param = self.noise_param_spin.value()
        
        # 应用噪声
        noisy_image = add_noise(self.main_window.current_image, noise_type, param)
        
        # 更新图像
        self.main_window.update_image(noisy_image)
    
    def on_apply_gamma(self):
        """应用伽马校正"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取伽马值
        gamma = self.gamma_spin.value()
        
        # 应用伽马校正
        corrected_image = gamma_correction(self.main_window.current_image, gamma)
        
        # 更新图像
        self.main_window.update_image(corrected_image)
