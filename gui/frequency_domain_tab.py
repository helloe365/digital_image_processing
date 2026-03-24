"""
频域处理选项卡模块
"""
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                           QSlider, QComboBox, QGroupBox, QFormLayout, QSpinBox,
                           QDoubleSpinBox, QCheckBox, QMessageBox, QTabWidget)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

from frequency_domain.fourier import (
    fft_transform,
    ifft_transform,
    create_frequency_filter,
    apply_frequency_filter,
    homomorphic_filter,
    bandpass_filter
)


class FrequencyDomainTab(QWidget):
    """频域处理选项卡类"""

    def __init__(self, parent=None):
        super().__init__(parent)

        # 保存对主窗口的引用
        self.main_window = parent

        # 保存频域数据
        self.dft_shift = None

        # 初始化UI
        self.init_ui()

    def init_ui(self):
        """初始化UI"""
        # 创建主布局
        main_layout = QVBoxLayout(self)

        # 创建选项卡部件
        tab_widget = QTabWidget()
        main_layout.addWidget(tab_widget)

        # 创建傅里叶变换选项卡
        fft_tab = QWidget()
        tab_widget.addTab(fft_tab, "傅里叶变换")

        # 创建滤波器选项卡
        filter_tab = QWidget()
        tab_widget.addTab(filter_tab, "频域滤波")

        # 创建同态滤波选项卡
        homomorphic_tab = QWidget()
        tab_widget.addTab(homomorphic_tab, "同态滤波")

        # 设置傅里叶变换选项卡
        self.setup_fft_tab(fft_tab)

        # 设置滤波器选项卡
        self.setup_filter_tab(filter_tab)

        # 设置同态滤波选项卡
        self.setup_homomorphic_tab(homomorphic_tab)

    def setup_fft_tab(self, tab):
        """设置傅里叶变换选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)

        # 创建傅里叶变换组
        fft_group = QGroupBox("傅里叶变换")
        fft_layout = QVBoxLayout(fft_group)

        # 执行傅里叶变换按钮
        self.fft_btn = QPushButton("执行傅里叶变换")
        self.fft_btn.clicked.connect(self.on_fft)
        fft_layout.addWidget(self.fft_btn)

        # 显示频谱按钮
        self.show_spectrum_btn = QPushButton("显示频谱")
        self.show_spectrum_btn.clicked.connect(self.on_show_spectrum)
        self.show_spectrum_btn.setEnabled(False)
        fft_layout.addWidget(self.show_spectrum_btn)

        # 执行逆傅里叶变换按钮
        self.ifft_btn = QPushButton("执行逆傅里叶变换")
        self.ifft_btn.clicked.connect(self.on_ifft)
        self.ifft_btn.setEnabled(False)
        fft_layout.addWidget(self.ifft_btn)

        # 添加傅里叶变换组到布局
        layout.addWidget(fft_group)

        # 添加弹性空间
        layout.addStretch(1)

    def setup_filter_tab(self, tab):
        """设置滤波器选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)

        # 创建滤波器组
        filter_group = QGroupBox("频域滤波器")
        filter_layout = QFormLayout(filter_group)

        # 滤波器类型下拉框
        self.filter_combo = QComboBox()
        self.filter_combo.addItem("理想低通滤波器", "ideal_lowpass")
        self.filter_combo.addItem("理想高通滤波器", "ideal_highpass")
        self.filter_combo.addItem("巴特沃斯低通滤波器", "butterworth_lowpass")
        self.filter_combo.addItem("巴特沃斯高通滤波器", "butterworth_highpass")
        self.filter_combo.addItem("高斯低通滤波器", "gaussian_lowpass")
        self.filter_combo.addItem("高斯高通滤波器", "gaussian_highpass")
        self.filter_combo.currentIndexChanged.connect(self.on_filter_type_changed)
        filter_layout.addRow("滤波器类型:", self.filter_combo)

        # 截止频率
        self.d0_spin = QSpinBox()
        self.d0_spin.setRange(1, 500)
        self.d0_spin.setValue(30)
        filter_layout.addRow("截止频率:", self.d0_spin)

        # 巴特沃斯阶数
        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 10)
        self.n_spin.setValue(2)
        filter_layout.addRow("阶数:", self.n_spin)

        # 应用滤波器按钮
        self.apply_filter_btn = QPushButton("应用滤波器")
        self.apply_filter_btn.clicked.connect(self.on_apply_filter)
        filter_layout.addRow("", self.apply_filter_btn)

        # 创建带通/带阻滤波器组
        bandpass_group = QGroupBox("带通/带阻滤波器")
        bandpass_layout = QFormLayout(bandpass_group)

        # 滤波器类型下拉框
        self.bandpass_combo = QComboBox()
        self.bandpass_combo.addItem("理想带通滤波器", "ideal")
        self.bandpass_combo.addItem("巴特沃斯带通滤波器", "butterworth")
        self.bandpass_combo.addItem("高斯带通滤波器", "gaussian")
        bandpass_layout.addRow("滤波器类型:", self.bandpass_combo)

        # 低截止频率
        self.d_low_spin = QSpinBox()
        self.d_low_spin.setRange(1, 500)
        self.d_low_spin.setValue(10)
        bandpass_layout.addRow("低截止频率:", self.d_low_spin)

        # 高截止频率
        self.d_high_spin = QSpinBox()
        self.d_high_spin.setRange(1, 500)
        self.d_high_spin.setValue(50)
        bandpass_layout.addRow("高截止频率:", self.d_high_spin)

        # 巴特沃斯阶数
        self.bandpass_n_spin = QSpinBox()
        self.bandpass_n_spin.setRange(1, 10)
        self.bandpass_n_spin.setValue(2)
        bandpass_layout.addRow("阶数:", self.bandpass_n_spin)

        # 应用带通滤波器按钮
        self.apply_bandpass_btn = QPushButton("应用带通滤波器")
        self.apply_bandpass_btn.clicked.connect(self.on_apply_bandpass)
        bandpass_layout.addRow("", self.apply_bandpass_btn)

        # 添加滤波器组到布局
        layout.addWidget(filter_group)
        layout.addWidget(bandpass_group)

        # 初始化UI状态
        self.on_filter_type_changed()

        # 添加弹性空间
        layout.addStretch(1)

    def setup_homomorphic_tab(self, tab):
        """设置同态滤波选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)

        # 创建同态滤波组
        homomorphic_group = QGroupBox("同态滤波")
        homomorphic_layout = QFormLayout(homomorphic_group)

        # 截止频率
        self.homo_d0_spin = QSpinBox()
        self.homo_d0_spin.setRange(1, 500)
        self.homo_d0_spin.setValue(30)
        homomorphic_layout.addRow("截止频率:", self.homo_d0_spin)

        # 低频增益
        self.gamma_low_spin = QDoubleSpinBox()
        self.gamma_low_spin.setRange(0.1, 1.0)
        self.gamma_low_spin.setValue(0.5)
        self.gamma_low_spin.setSingleStep(0.1)
        homomorphic_layout.addRow("低频增益:", self.gamma_low_spin)

        # 高频增益
        self.gamma_high_spin = QDoubleSpinBox()
        self.gamma_high_spin.setRange(1.0, 5.0)
        self.gamma_high_spin.setValue(2.0)
        self.gamma_high_spin.setSingleStep(0.1)
        homomorphic_layout.addRow("高频增益:", self.gamma_high_spin)

        # 锐化参数
        self.c_spin = QDoubleSpinBox()
        self.c_spin.setRange(0.1, 10.0)
        self.c_spin.setValue(1.0)
        self.c_spin.setSingleStep(0.1)
        homomorphic_layout.addRow("锐化参数:", self.c_spin)

        # 应用同态滤波按钮
        self.apply_homomorphic_btn = QPushButton("应用同态滤波")
        self.apply_homomorphic_btn.clicked.connect(self.on_apply_homomorphic)
        homomorphic_layout.addRow("", self.apply_homomorphic_btn)

        # 添加同态滤波组到布局
        layout.addWidget(homomorphic_group)

        # 添加弹性空间
        layout.addStretch(1)

    def on_filter_type_changed(self):
        """滤波器类型改变"""
        filter_type = self.filter_combo.currentData()

        # 显示/隐藏巴特沃斯阶数
        is_butterworth = "butterworth" in filter_type
        self.n_spin.setVisible(is_butterworth)

    def on_fft(self):
        """执行傅里叶变换"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        try:
            # 执行傅里叶变换
            spectrum, dft_data = fft_transform(self.main_window.current_image)
            self.dft_shift = dft_data  # 保存包含原始尺寸的元组

            # 更新图像
            self.main_window.update_image(spectrum)

            # 启用相关按钮
            self.show_spectrum_btn.setEnabled(True)
            self.ifft_btn.setEnabled(True)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"执行傅里叶变换时出错: {str(e)}")

    def on_show_spectrum(self):
        """显示频谱"""
        if self.dft_shift is None:
            QMessageBox.warning(self, "警告", "请先执行傅里叶变换")
            return

        try:
            # 从保存的数据中提取dft_shift数组
            if isinstance(self.dft_shift, tuple):
                dft_shift_array = self.dft_shift[0]
            else:
                dft_shift_array = self.dft_shift

            # 计算幅度谱
            magnitude_spectrum = cv2.magnitude(dft_shift_array[:, :, 0], dft_shift_array[:, :, 1])

            # 对数变换以便于可视化
            magnitude_spectrum = np.log1p(magnitude_spectrum)

            # 归一化到[0, 255]
            magnitude_spectrum_normalized = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)

            # 确保没有无效值
            magnitude_spectrum_normalized = np.nan_to_num(magnitude_spectrum_normalized, nan=0, posinf=255, neginf=0)

            # 更新图像
            self.main_window.update_image(magnitude_spectrum_normalized.astype(np.uint8))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"显示频谱时出错: {str(e)}")

    def on_ifft(self):
        """执行逆傅里叶变换"""
        if self.dft_shift is None:
            QMessageBox.warning(self, "警告", "请先执行傅里叶变换")
            return

        try:
            # 执行逆傅里叶变换
            image_back = ifft_transform(self.dft_shift)

            # 更新图像
            self.main_window.update_image(image_back)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"执行逆傅里叶变换时出错: {str(e)}")

    def on_apply_filter(self):
        """应用频域滤波器"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        # 获取滤波器类型和参数
        filter_type = self.filter_combo.currentData()
        d0 = self.d0_spin.value()
        n = self.n_spin.value()

        try:
            # 创建滤波器 (不需要预先转换为灰度，apply_frequency_filter会处理)
            # 使用原始图像的形状创建滤波器
            filter_mask = create_frequency_filter(self.main_window.current_image.shape[:2], filter_type, d0, n)

            # 应用滤波器 (不需要扩展为3D数组，apply_frequency_filter会处理)
            filtered_image = apply_frequency_filter(self.main_window.current_image, filter_mask)

            # 更新图像
            self.main_window.update_image(filtered_image)
        except RuntimeError as e:
            # 显示更友好的错误信息
            QMessageBox.critical(self, "错误", str(e))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用频域滤波器时出错: {str(e)}")

    def on_apply_bandpass(self):
        """应用带通滤波器"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        # 获取滤波器类型和参数
        filter_type = self.bandpass_combo.currentData()
        d_low = self.d_low_spin.value()
        d_high = self.d_high_spin.value()
        n = self.bandpass_n_spin.value()

        try:
            # 应用带通滤波器
            filtered_image = bandpass_filter(self.main_window.current_image, d_low, d_high, filter_type, n)

            # 更新图像
            self.main_window.update_image(filtered_image)
        except RuntimeError as e:
            # 显示更友好的错误信息
            QMessageBox.critical(self, "错误", str(e))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用带通滤波器时出错: {str(e)}")

    def on_apply_homomorphic(self):
        """应用同态滤波"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        # 获取参数
        d0 = self.homo_d0_spin.value()
        gamma_low = self.gamma_low_spin.value()
        gamma_high = self.gamma_high_spin.value()
        c = self.c_spin.value()

        try:
            # 应用同态滤波
            filtered_image = homomorphic_filter(self.main_window.current_image, d0, gamma_low, gamma_high, c)

            # 更新图像
            self.main_window.update_image(filtered_image)
        except RuntimeError as e:
            # 显示更友好的错误信息
            QMessageBox.critical(self, "错误", str(e))
        except Exception as e:
            QMessageBox.critical(self, "错误", f"应用同态滤波时出错: {str(e)}")
