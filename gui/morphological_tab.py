"""
形态学处理选项卡模块
"""
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                           QSlider, QComboBox, QGroupBox, QFormLayout, QSpinBox,
                           QDoubleSpinBox, QCheckBox, QMessageBox, QTabWidget)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from morphological.operations import (
    create_structuring_element,
    erosion,
    dilation,
    opening,
    closing,
    morphological_gradient,
    top_hat,
    black_hat,
    hit_miss_transform,
    skeletonize,
    connected_components,
    watershed_segmentation
)
from spatial_domain.transformations import threshold_binary, otsu_threshold


class MorphologicalTab(QWidget):
    """形态学处理选项卡类"""
    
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
        
        # 创建基本操作选项卡
        basic_tab = QWidget()
        tab_widget.addTab(basic_tab, "基本操作")
        
        # 创建高级操作选项卡
        advanced_tab = QWidget()
        tab_widget.addTab(advanced_tab, "高级操作")
        
        # 设置基本操作选项卡
        self.setup_basic_tab(basic_tab)
        
        # 设置高级操作选项卡
        self.setup_advanced_tab(advanced_tab)
    
    def setup_basic_tab(self, tab):
        """设置基本操作选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)
        
        # 创建结构元素组
        se_group = QGroupBox("结构元素")
        se_layout = QFormLayout(se_group)
        
        # 结构元素形状下拉框
        self.se_shape_combo = QComboBox()
        self.se_shape_combo.addItem("矩形", "rect")
        self.se_shape_combo.addItem("椭圆", "ellipse")
        self.se_shape_combo.addItem("十字形", "cross")
        se_layout.addRow("形状:", self.se_shape_combo)
        
        # 结构元素宽度
        self.se_width_spin = QSpinBox()
        self.se_width_spin.setRange(3, 21)
        self.se_width_spin.setValue(3)
        self.se_width_spin.setSingleStep(2)  # 确保只有奇数
        se_layout.addRow("宽度:", self.se_width_spin)
        
        # 结构元素高度
        self.se_height_spin = QSpinBox()
        self.se_height_spin.setRange(3, 21)
        self.se_height_spin.setValue(3)
        self.se_height_spin.setSingleStep(2)  # 确保只有奇数
        se_layout.addRow("高度:", self.se_height_spin)
        
        # 创建基本操作组
        basic_ops_group = QGroupBox("基本操作")
        basic_ops_layout = QFormLayout(basic_ops_group)
        
        # 操作类型下拉框
        self.basic_op_combo = QComboBox()
        self.basic_op_combo.addItem("腐蚀", "erosion")
        self.basic_op_combo.addItem("膨胀", "dilation")
        self.basic_op_combo.addItem("开运算", "opening")
        self.basic_op_combo.addItem("闭运算", "closing")
        self.basic_op_combo.addItem("形态学梯度", "gradient")
        self.basic_op_combo.addItem("顶帽变换", "tophat")
        self.basic_op_combo.addItem("黑帽变换", "blackhat")
        basic_ops_layout.addRow("操作:", self.basic_op_combo)
        
        # 迭代次数
        self.iterations_spin = QSpinBox()
        self.iterations_spin.setRange(1, 10)
        self.iterations_spin.setValue(1)
        basic_ops_layout.addRow("迭代次数:", self.iterations_spin)
        
        # 应用操作按钮
        self.apply_basic_op_btn = QPushButton("应用操作")
        self.apply_basic_op_btn.clicked.connect(self.on_apply_basic_op)
        basic_ops_layout.addRow("", self.apply_basic_op_btn)
        
        # 添加所有组到布局
        layout.addWidget(se_group)
        layout.addWidget(basic_ops_group)
        
        # 添加弹性空间
        layout.addStretch(1)
    
    def setup_advanced_tab(self, tab):
        """设置高级操作选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)
        
        # 创建高级操作组
        advanced_ops_group = QGroupBox("高级操作")
        advanced_ops_layout = QFormLayout(advanced_ops_group)
        
        # 操作类型下拉框
        self.advanced_op_combo = QComboBox()
        self.advanced_op_combo.addItem("骨架提取", "skeletonize")
        self.advanced_op_combo.addItem("连通区域分析", "connected_components")
        advanced_ops_layout.addRow("操作:", self.advanced_op_combo)
        
        # 连通性
        self.connectivity_combo = QComboBox()
        self.connectivity_combo.addItem("4-连通", 4)
        self.connectivity_combo.addItem("8-连通", 8)
        advanced_ops_layout.addRow("连通性:", self.connectivity_combo)
        
        # 应用操作按钮
        self.apply_advanced_op_btn = QPushButton("应用操作")
        self.apply_advanced_op_btn.clicked.connect(self.on_apply_advanced_op)
        advanced_ops_layout.addRow("", self.apply_advanced_op_btn)
        
        # 创建分水岭分割组
        watershed_group = QGroupBox("分水岭分割")
        watershed_layout = QVBoxLayout(watershed_group)
        
        # 分水岭分割说明
        watershed_label = QLabel("分水岭分割需要先对图像进行标记，然后再应用分割算法。")
        watershed_label.setWordWrap(True)
        watershed_layout.addWidget(watershed_label)
        
        # 创建标记按钮
        self.create_markers_btn = QPushButton("创建标记")
        self.create_markers_btn.clicked.connect(self.on_create_markers)
        watershed_layout.addWidget(self.create_markers_btn)
        
        # 应用分水岭分割按钮
        self.apply_watershed_btn = QPushButton("应用分水岭分割")
        self.apply_watershed_btn.clicked.connect(self.on_apply_watershed)
        self.apply_watershed_btn.setEnabled(False)
        watershed_layout.addWidget(self.apply_watershed_btn)
        
        # 添加所有组到布局
        layout.addWidget(advanced_ops_group)
        layout.addWidget(watershed_group)
        
        # 添加弹性空间
        layout.addStretch(1)
        
        # 保存分水岭标记
        self.markers = None
    
    def on_apply_basic_op(self):
        """应用基本形态学操作"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        try:
            # 确保图像是二值的或灰度的
            if len(self.main_window.current_image.shape) > 2:
                image = cv2.cvtColor(self.main_window.current_image, cv2.COLOR_RGB2GRAY)
                _, image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            else:
                image = self.main_window.current_image.copy()
                if image.dtype != np.uint8:
                    image = (image * 255).astype(np.uint8)
                _, image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
            
            # 创建结构元素
            se_shape = self.se_shape_combo.currentData()
            se_width = self.se_width_spin.value()
            se_height = self.se_height_spin.value()
            
            # 确保宽度和高度是奇数
            if se_width % 2 == 0:
                se_width += 1
            if se_height % 2 == 0:
                se_height += 1
            
            kernel = create_structuring_element(se_shape, (se_width, se_height))
            
            # 获取操作类型和迭代次数
            op_type = self.basic_op_combo.currentData()
            iterations = self.iterations_spin.value()
            
            # 应用相应的操作
            if op_type == "erosion":
                result = erosion(image, kernel, iterations)
            elif op_type == "dilation":
                result = dilation(image, kernel, iterations)
            elif op_type == "opening":
                result = opening(image, kernel)
            elif op_type == "closing":
                result = closing(image, kernel)
            elif op_type == "gradient":
                result = morphological_gradient(image, kernel)
            elif op_type == "tophat":
                result = top_hat(image, kernel)
            elif op_type == "blackhat":
                result = black_hat(image, kernel)
            else:
                QMessageBox.warning(self, "警告", "未知的操作类型")
                return
            
            # 更新图像
            self.main_window.update_image(result)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用形态学操作时出错: {str(e)}")
    
    def on_apply_advanced_op(self):
        """应用高级形态学操作"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        try:
            # 获取操作类型
            op_type = self.advanced_op_combo.currentData()
            
            if op_type == "skeletonize":
                # 应用骨架提取
                result = skeletonize(self.main_window.current_image)
                self.main_window.update_image(result)
            
            elif op_type == "connected_components":
                # 获取连通性
                connectivity = self.connectivity_combo.currentData()
                
                # 应用连通区域分析
                num_labels, labels, stats, centroids = connected_components(
                    self.main_window.current_image, connectivity)
                
                # 创建彩色标记图像
                label_hue = np.uint8(179 * labels / np.max(labels))
                blank_ch = 255 * np.ones_like(label_hue)
                labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
                labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2RGB)
                
                # 将背景设为黑色
                labeled_img[label_hue == 0] = 0
                
                # 更新图像
                self.main_window.update_image(labeled_img)
                
                # 显示连通区域信息
                QMessageBox.information(self, "连通区域分析", 
                                      f"找到 {num_labels-1} 个连通区域（不包括背景）")
            
            else:
                QMessageBox.warning(self, "警告", "未知的操作类型")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用高级形态学操作时出错: {str(e)}")
    
    def on_create_markers(self):
        """创建分水岭分割的标记"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return
        
        try:
            # 确保图像是灰度的
            if len(self.main_window.current_image.shape) > 2:
                gray = cv2.cvtColor(self.main_window.current_image, cv2.COLOR_RGB2GRAY)
            else:
                gray = self.main_window.current_image.copy()
            
            # 二值化
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # 噪声去除
            kernel = np.ones((3, 3), np.uint8)
            opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
            
            # 确定背景区域
            sure_bg = cv2.dilate(opening, kernel, iterations=3)
            
            # 距离变换
            dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
            
            # 确定前景区域
            ret, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
            sure_fg = sure_fg.astype(np.uint8)
            
            # 查找未知区域
            unknown = cv2.subtract(sure_bg, sure_fg)
            
            # 标记
            ret, markers = cv2.connectedComponents(sure_fg)
            
            # 为所有的标记加1，保证背景是0而不是1
            markers = markers + 1
            
            # 标记未知区域为0
            markers[unknown == 255] = 0
            
            # 保存标记
            self.markers = markers
            
            # 启用分水岭分割按钮
            self.apply_watershed_btn.setEnabled(True)
            
            # 显示标记图像
            markers_display = np.uint8(255 * markers / np.max(markers))
            self.main_window.update_image(markers_display)
            
            QMessageBox.information(self, "标记创建", "已成功创建分水岭分割的标记")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"创建标记时出错: {str(e)}")
    
    def on_apply_watershed(self):
        """应用分水岭分割"""
        if self.main_window.current_image is None or self.markers is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像并创建标记")
            return
        
        try:
            # 确保图像是彩色的
            if len(self.main_window.current_image.shape) == 2:
                image = cv2.cvtColor(self.main_window.current_image, cv2.COLOR_GRAY2BGR)
            else:
                image = self.main_window.current_image.copy()
                if image.shape[2] == 3:
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            
            # 应用分水岭分割
            markers = watershed_segmentation(image, self.markers.copy())
            
            # 创建彩色标记图像
            label_hue = np.uint8(179 * markers / np.max(markers))
            blank_ch = 255 * np.ones_like(label_hue)
            labeled_img = cv2.merge([label_hue, blank_ch, blank_ch])
            labeled_img = cv2.cvtColor(labeled_img, cv2.COLOR_HSV2RGB)
            
            # 将背景设为黑色
            labeled_img[label_hue == 0] = 0
            
            # 更新图像
            self.main_window.update_image(labeled_img)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用分水岭分割时出错: {str(e)}")
