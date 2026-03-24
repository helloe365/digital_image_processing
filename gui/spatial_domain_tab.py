"""
空域处理选项卡模块
"""
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                           QSlider, QComboBox, QGroupBox, QFormLayout, QSpinBox,
                           QDoubleSpinBox, QCheckBox, QMessageBox, QTabWidget)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

from spatial_domain.filters import (
    mean_filter,
    gaussian_filter,
    median_filter,
    bilateral_filter,
    laplacian_filter,
    sobel_filter,
    canny_edge_detector,
    unsharp_masking,
    custom_filter
)
from spatial_domain.transformations import (
    histogram_equalization,
    adaptive_histogram_equalization,
    threshold_binary,
    adaptive_threshold,
    otsu_threshold,
    piecewise_linear_transform,
    log_transform,
    power_law_transform
)


class SpatialDomainTab(QWidget):
    """空域处理选项卡类"""
    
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
        
        # 创建选项卡部件
        tab_widget = QTabWidget()
        main_layout.addWidget(tab_widget)
        
        # 创建滤波器选项卡
        filters_tab = QWidget()
        tab_widget.addTab(filters_tab, "滤波器")
        
        # 创建变换选项卡
        transformations_tab = QWidget()
        tab_widget.addTab(transformations_tab, "变换")
        
        # 创建边缘检测选项卡
        edge_detection_tab = QWidget()
        tab_widget.addTab(edge_detection_tab, "边缘检测")
        
        # 设置滤波器选项卡
        self.setup_filters_tab(filters_tab)
        
        # 设置变换选项卡
        self.setup_transformations_tab(transformations_tab)
        
        # 设置边缘检测选项卡
        self.setup_edge_detection_tab(edge_detection_tab)
    
    def setup_filters_tab(self, tab):
        """设置滤波器选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)
        
        # 创建滤波器类型组
        filter_group = QGroupBox("滤波器类型")
        filter_layout = QFormLayout(filter_group)
        
        # 滤波器类型下拉框
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("均值滤波", "mean")
        self.filter_combo.addItem("高斯滤波", "gaussian")
        self.filter_combo.addItem("中值滤波", "median")
        self.filter_combo.addItem("双边滤波", "bilateral")
        self.filter_combo.addItem("非锐化掩蔽", "unsharp")
        self.filter_combo.currentIndexChanged.connect(self.on_filter_type_changed)
        filter_layout.addRow("滤波器:", self.filter_combo)
        
        # 核大小
        self.kernel_size_spin = QSpinBox()
        self.kernel_size_spin.setRange(3, 25)
        self.kernel_size_spin.setValue(3)
        self.kernel_size_spin.setSingleStep(2)  # 确保只有奇数
        filter_layout.addRow("核大小:", self.kernel_size_spin)
        
        # 高斯滤波参数
        self.sigma_spin = QDoubleSpinBox()
        self.sigma_spin.setRange(0.1, 10.0)
        self.sigma_spin.setValue(1.0)
        self.sigma_spin.setSingleStep(0.1)
        filter_layout.addRow("Sigma:", self.sigma_spin)
        
        # 双边滤波参数
        self.sigma_color_spin = QDoubleSpinBox()
        self.sigma_color_spin.setRange(1.0, 200.0)
        self.sigma_color_spin.setValue(75.0)
        self.sigma_color_spin.setSingleStep(1.0)
        filter_layout.addRow("Sigma Color:", self.sigma_color_spin)
        
        self.sigma_space_spin = QDoubleSpinBox()
        self.sigma_space_spin.setRange(1.0, 200.0)
        self.sigma_space_spin.setValue(75.0)
        self.sigma_space_spin.setSingleStep(1.0)
        filter_layout.addRow("Sigma Space:", self.sigma_space_spin)
        
        # 非锐化掩蔽参数
        self.amount_spin = QDoubleSpinBox()
        self.amount_spin.setRange(0.1, 5.0)
        self.amount_spin.setValue(1.0)
        self.amount_spin.setSingleStep(0.1)
        filter_layout.addRow("锐化强度:", self.amount_spin)
        
        # 应用滤波按钮
        self.apply_filter_btn = QPushButton("应用滤波")
        self.apply_filter_btn.clicked.connect(self.on_apply_filter)
        filter_layout.addRow("", self.apply_filter_btn)
        
        # 添加滤波器组到布局
        layout.addWidget(filter_group)
        
        # 初始化UI状态
        self.on_filter_type_changed()
        
        # 添加弹性空间
        layout.addStretch(1)
    
    def setup_transformations_tab(self, tab):
        """设置变换选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)
        
        # 创建直方图均衡化组
        histogram_group = QGroupBox("直方图均衡化")
        histogram_layout = QVBoxLayout(histogram_group)
        
        # 标准直方图均衡化按钮
        self.hist_eq_btn = QPushButton("标准直方图均衡化")
        self.hist_eq_btn.clicked.connect(self.on_histogram_equalization)
        histogram_layout.addWidget(self.hist_eq_btn)
        
        # 自适应直方图均衡化按钮
        self.adaptive_hist_eq_btn = QPushButton("自适应直方图均衡化")
        self.adaptive_hist_eq_btn.clicked.connect(self.on_adaptive_histogram_equalization)
        histogram_layout.addWidget(self.adaptive_hist_eq_btn)
        
        # 创建阈值处理组
        threshold_group = QGroupBox("阈值处理")
        threshold_layout = QFormLayout(threshold_group)
        
        # 阈值类型下拉框
        self.threshold_combo = QComboBox()
        self.threshold_combo.addItem("二值化", "binary")
        self.threshold_combo.addItem("自适应阈值", "adaptive")
        self.threshold_combo.addItem("Otsu阈值", "otsu")
        threshold_layout.addRow("阈值类型:", self.threshold_combo)
        
        # 阈值
        self.threshold_spin = QSpinBox()
        self.threshold_spin.setRange(0, 255)
        self.threshold_spin.setValue(127)
        threshold_layout.addRow("阈值:", self.threshold_spin)
        
        # 最大值
        self.max_value_spin = QSpinBox()
        self.max_value_spin.setRange(0, 255)
        self.max_value_spin.setValue(255)
        threshold_layout.addRow("最大值:", self.max_value_spin)
        
        # 应用阈值按钮
        self.apply_threshold_btn = QPushButton("应用阈值")
        self.apply_threshold_btn.clicked.connect(self.on_apply_threshold)
        threshold_layout.addRow("", self.apply_threshold_btn)
        
        # 创建灰度变换组
        transform_group = QGroupBox("灰度变换")
        transform_layout = QFormLayout(transform_group)
        
        # 变换类型下拉框
        self.transform_combo = QComboBox()
        self.transform_combo.addItem("对数变换", "log")
        self.transform_combo.addItem("幂律变换", "power")
        transform_layout.addRow("变换类型:", self.transform_combo)
        
        # 伽马值
        self.transform_gamma_spin = QDoubleSpinBox()
        self.transform_gamma_spin.setRange(0.1, 5.0)
        self.transform_gamma_spin.setValue(1.0)
        self.transform_gamma_spin.setSingleStep(0.1)
        transform_layout.addRow("伽马值:", self.transform_gamma_spin)
        
        # 应用变换按钮
        self.apply_transform_btn = QPushButton("应用变换")
        self.apply_transform_btn.clicked.connect(self.on_apply_transform)
        transform_layout.addRow("", self.apply_transform_btn)
        
        # 添加所有组到布局
        layout.addWidget(histogram_group)
        layout.addWidget(threshold_group)
        layout.addWidget(transform_group)
        
        # 添加弹性空间
        layout.addStretch(1)
    
    def setup_edge_detection_tab(self, tab):
        """设置边缘检测选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)
        
        # 创建边缘检测组
        edge_group = QGroupBox("边缘检测")
        edge_layout = QFormLayout(edge_group)
        
        # 边缘检测类型下拉框
        self.edge_combo = QComboBox()
        self.edge_combo.addItem("Sobel算子", "sobel")
        self.edge_combo.addItem("拉普拉斯算子", "laplacian")
        self.edge_combo.addItem("Canny边缘检测", "canny")
        self.edge_combo.currentIndexChanged.connect(self.on_edge_type_changed)
        edge_layout.addRow("检测类型:", self.edge_combo)
        
        # Sobel参数
        self.dx_spin = QSpinBox()
        self.dx_spin.setRange(0, 2)
        self.dx_spin.setValue(1)
        edge_layout.addRow("X方向导数阶数:", self.dx_spin)
        
        self.dy_spin = QSpinBox()
        self.dy_spin.setRange(0, 2)
        self.dy_spin.setValue(1)
        edge_layout.addRow("Y方向导数阶数:", self.dy_spin)
        
        # Canny参数
        self.threshold1_spin = QSpinBox()
        self.threshold1_spin.setRange(0, 255)
        self.threshold1_spin.setValue(100)
        edge_layout.addRow("阈值1:", self.threshold1_spin)
        
        self.threshold2_spin = QSpinBox()
        self.threshold2_spin.setRange(0, 255)
        self.threshold2_spin.setValue(200)
        edge_layout.addRow("阈值2:", self.threshold2_spin)
        
        # 应用边缘检测按钮
        self.apply_edge_btn = QPushButton("应用边缘检测")
        self.apply_edge_btn.clicked.connect(self.on_apply_edge_detection)
        edge_layout.addRow("", self.apply_edge_btn)
        
        # 添加边缘检测组到布局
        layout.addWidget(edge_group)
        
        # 初始化UI状态
        self.on_edge_type_changed()
        
        # 添加弹性空间
        layout.addStretch(1)
    
    def on_filter_type_changed(self):
        """滤波器类型改变"""
        filter_type = self.filter_combo.currentData()
        
        # 隐藏所有参数
        self.sigma_spin.setVisible(False)
        self.sigma_color_spin.setVisible(False)
        self.sigma_space_spin.setVisible(False)
        self.amount_spin.setVisible(False)
        
        # 根据滤波器类型显示相应参数
        if filter_type == "gaussian":
            self.sigma_spin.setVisible(True)
        elif filter_type == "bilateral":
            self.sigma_color_spin.setVisible(True)
            self.sigma_space_spin.setVisible(True)
        elif filter_type == "unsharp":
            self.sigma_spin.setVisible(True)
            self.amount_spin.setVisible(True)
    
    def on_edge_type_changed(self):
        """边缘检测类型改变"""
        edge_type = self.edge_combo.currentData()
        
        # 隐藏所有参数
        self.dx_spin.setVisible(False)
        self.dy_spin.setVisible(False)
        self.threshold1_spin.setVisible(False)
        self.threshold2_spin.setVisible(False)
        
        # 根据边缘检测类型显示相应参数
        if edge_type == "sobel":
            self.dx_spin.setVisible(True)
            self.dy_spin.setVisible(True)
        elif edge_type == "canny":
            self.threshold1_spin.setVisible(True)
            self.threshold2_spin.setVisible(True)
    
    def on_apply_filter(self):
        """应用滤波"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取滤波器类型和参数
        filter_type = self.filter_combo.currentData()
        kernel_size = self.kernel_size_spin.value()
        
        # 确保核大小是奇数
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        try:
            # 应用相应的滤波器
            if filter_type == "mean":
                filtered_image = mean_filter(self.main_window.current_image, kernel_size)
            elif filter_type == "gaussian":
                sigma = self.sigma_spin.value()
                filtered_image = gaussian_filter(self.main_window.current_image, kernel_size, sigma)
            elif filter_type == "median":
                filtered_image = median_filter(self.main_window.current_image, kernel_size)
            elif filter_type == "bilateral":
                sigma_color = self.sigma_color_spin.value()
                sigma_space = self.sigma_space_spin.value()
                filtered_image = bilateral_filter(self.main_window.current_image, kernel_size, sigma_color, sigma_space)
            elif filter_type == "unsharp":
                sigma = self.sigma_spin.value()
                amount = self.amount_spin.value()
                filtered_image = unsharp_masking(self.main_window.current_image, kernel_size, sigma, amount)
            else:
                QMessageBox.warning(self, "警告", "未知的滤波器类型")
                return
            
            # 更新图像
            self.main_window.update_image(filtered_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用滤波器时出错: {str(e)}")
    
    def on_histogram_equalization(self):
        """应用直方图均衡化"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        try:
            # 应用直方图均衡化
            equalized_image = histogram_equalization(self.main_window.current_image)
            
            # 更新图像
            self.main_window.update_image(equalized_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用直方图均衡化时出错: {str(e)}")
    
    def on_adaptive_histogram_equalization(self):
        """应用自适应直方图均衡化"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        try:
            # 应用自适应直方图均衡化
            equalized_image = adaptive_histogram_equalization(self.main_window.current_image)
            
            # 更新图像
            self.main_window.update_image(equalized_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用自适应直方图均衡化时出错: {str(e)}")
    
    def on_apply_threshold(self):
        """应用阈值处理"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取阈值类型和参数
        threshold_type = self.threshold_combo.currentData()
        threshold = self.threshold_spin.value()
        max_value = self.max_value_spin.value()
        
        try:
            # 应用相应的阈值处理
            if threshold_type == "binary":
                _, thresholded_image = threshold_binary(self.main_window.current_image, threshold, max_value)
            elif threshold_type == "adaptive":
                thresholded_image = adaptive_threshold(self.main_window.current_image, max_value)
            elif threshold_type == "otsu":
                _, thresholded_image = otsu_threshold(self.main_window.current_image, max_value)
            else:
                QMessageBox.warning(self, "警告", "未知的阈值类型")
                return
            
            # 更新图像
            self.main_window.update_image(thresholded_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用阈值处理时出错: {str(e)}")
    
    def on_apply_transform(self):
        """应用灰度变换"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取变换类型和参数
        transform_type = self.transform_combo.currentData()
        gamma = self.transform_gamma_spin.value()
        
        try:
            # 应用相应的灰度变换
            if transform_type == "log":
                transformed_image = log_transform(self.main_window.current_image)
            elif transform_type == "power":
                transformed_image = power_law_transform(self.main_window.current_image, gamma)
            else:
                QMessageBox.warning(self, "警告", "未知的变换类型")
                return
            
            # 更新图像
            self.main_window.update_image(transformed_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用灰度变换时出错: {str(e)}")
    
    def on_apply_edge_detection(self):
        """应用边缘检测"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        # 获取边缘检测类型和参数
        edge_type = self.edge_combo.currentData()
        
        try:
            # 应用相应的边缘检测
            if edge_type == "sobel":
                dx = self.dx_spin.value()
                dy = self.dy_spin.value()
                edge_image = sobel_filter(self.main_window.current_image, dx, dy)
            elif edge_type == "laplacian":
                edge_image = laplacian_filter(self.main_window.current_image)
            elif edge_type == "canny":
                threshold1 = self.threshold1_spin.value()
                threshold2 = self.threshold2_spin.value()
                edge_image = canny_edge_detector(self.main_window.current_image, threshold1, threshold2)
            else:
                QMessageBox.warning(self, "警告", "未知的边缘检测类型")
                return
            
            # 更新图像
            self.main_window.update_image(edge_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用边缘检测时出错: {str(e)}")
