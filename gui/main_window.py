"""
主窗口模块
"""
import os
import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
                           QLabel, QPushButton, QFileDialog, QMessageBox,
                           QTabWidget, QSplitter, QAction, QMenu, QToolBar,
                           QStatusBar, QApplication)
from PyQt5.QtGui import QPixmap, QImage, QIcon, QFont
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot

from gui.basic_operations_tab import BasicOperationsTab
from gui.spatial_domain_tab import SpatialDomainTab
from gui.frequency_domain_tab import FrequencyDomainTab
from gui.morphological_tab import MorphologicalTab
from gui.digit_recognition_tab import DigitRecognitionTab
from utils.image_io import read_image, save_image

app = QApplication(sys.argv)
font = QFont("Microsoft YaHei", 9)  # 使用微软雅黑字体
app.setFont(font)

class MainWindow(QMainWindow):
    """主窗口类"""

    def __init__(self):
        super().__init__()

        # 设置窗口标题和大小
        self.setWindowTitle("数字图像处理系统")
        self.resize(1200, 800)

        # 初始化UI
        self.init_ui()

        # 当前图像
        self.current_image = None
        self.current_image_path = None

        # 图像历史记录
        self.image_history = []
        self.history_index = -1
        self.max_history = 20

        # 状态栏
        self.statusBar().showMessage("就绪")

    def init_ui(self):
        """初始化UI"""
        # 创建中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # 创建主布局
        main_layout = QVBoxLayout(central_widget)

        # 创建工具栏
        self.create_toolbar()

        # 创建菜单栏
        self.create_menu()

        # 创建分割器
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)

        # 创建图像显示区域
        self.image_display = QLabel("请打开一张图像")
        self.image_display.setAlignment(Qt.AlignCenter)
        self.image_display.setMinimumSize(400, 400)
        self.image_display.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ddd;")
        splitter.addWidget(self.image_display)

        # 创建选项卡部件
        self.tab_widget = QTabWidget()
        splitter.addWidget(self.tab_widget)

        # 设置分割器的初始大小
        splitter.setSizes([600, 600])

        # 添加各个功能选项卡
        self.basic_tab = BasicOperationsTab(self)
        self.spatial_tab = SpatialDomainTab(self)
        self.frequency_tab = FrequencyDomainTab(self)
        self.morphological_tab = MorphologicalTab(self)
        self.digit_recognition_tab = DigitRecognitionTab(self)

        self.tab_widget.addTab(self.basic_tab, "基本操作")
        self.tab_widget.addTab(self.spatial_tab, "空域处理")
        self.tab_widget.addTab(self.frequency_tab, "频域处理")
        self.tab_widget.addTab(self.morphological_tab, "形态学处理")
        self.tab_widget.addTab(self.digit_recognition_tab, "手写数字识别")

        # 创建状态栏
        self.statusBar().showMessage("就绪")

    def create_menu(self):
        """创建菜单栏"""
        # 文件菜单
        file_menu = self.menuBar().addMenu("文件")

        open_action = QAction("打开", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        save_action = QAction("保存", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_image)
        file_menu.addAction(save_action)

        save_as_action = QAction("另存为", self)
        save_as_action.setShortcut("Ctrl+Shift+S")
        save_as_action.triggered.connect(self.save_image_as)
        file_menu.addAction(save_as_action)

        file_menu.addSeparator()

        exit_action = QAction("退出", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # 编辑菜单
        edit_menu = self.menuBar().addMenu("编辑")

        undo_action = QAction("撤销", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.undo)
        edit_menu.addAction(undo_action)

        redo_action = QAction("重做", self)
        redo_action.setShortcut("Ctrl+Y")
        redo_action.triggered.connect(self.redo)
        edit_menu.addAction(redo_action)

        # 帮助菜单
        help_menu = self.menuBar().addMenu("帮助")

        about_action = QAction("关于", self)
        about_action.triggered.connect(self.show_about)
        help_menu.addAction(about_action)

    def create_toolbar(self):
        """创建工具栏"""
        toolbar = QToolBar("工具栏")
        self.addToolBar(toolbar)

        # 打开图像
        open_action = QAction("打开图像", self)
        open_action.triggered.connect(self.open_image)
        toolbar.addAction(open_action)

        # 保存图像
        save_action = QAction("保存图像", self)
        save_action.triggered.connect(self.save_image)
        toolbar.addAction(save_action)

        toolbar.addSeparator()

        # 撤销
        undo_action = QAction("撤销", self)
        undo_action.triggered.connect(self.undo)
        toolbar.addAction(undo_action)

        # 重做
        redo_action = QAction("重做", self)
        redo_action.triggered.connect(self.redo)
        toolbar.addAction(redo_action)

    def open_image(self):
        """打开图像"""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(
            self, "打开图像", "",
            "图像文件 (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;所有文件 (*)",
            options=options
        )

        if file_path:
            try:
                # 读取图像
                image = read_image(file_path)

                # 更新当前图像
                self.update_image(image, file_path)

                # 更新状态栏
                self.statusBar().showMessage(f"已打开图像: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法打开图像: {str(e)}")

    def save_image(self):
        """保存图像"""
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "没有图像可保存")
            return

        if self.current_image_path:
            try:
                # 保存图像，使用默认的images文件夹
                save_image(self.current_image, self.current_image_path, use_images_folder=True)

                # 更新状态栏
                self.statusBar().showMessage(f"已保存图像: {self.current_image_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法保存图像: {str(e)}")
        else:
            self.save_image_as()

    def save_image_as(self):
        """另存为图像"""
        if self.current_image is None:
            QMessageBox.warning(self, "警告", "没有图像可保存")
            return

        # 设置默认保存目录为images文件夹
        images_folder = os.path.join(os.getcwd(), 'images')
        if not os.path.exists(images_folder):
            os.makedirs(images_folder)

        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存图像", images_folder,
            "PNG图像 (*.png);;JPEG图像 (*.jpg *.jpeg);;BMP图像 (*.bmp);;TIFF图像 (*.tif *.tiff)",
            options=options
        )

        if file_path:
            try:
                # 保存图像，使用默认的images文件夹
                save_image(self.current_image, file_path, use_images_folder=True)

                # 更新当前图像路径
                self.current_image_path = file_path

                # 更新状态栏
                self.statusBar().showMessage(f"已保存图像: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "错误", f"无法保存图像: {str(e)}")

    def update_image(self, image, file_path=None, add_to_history=True):
        """
        更新图像显示

        Args:
            image: 要显示的图像
            file_path: 图像文件路径（可选）
            add_to_history: 是否添加到历史记录（默认为True）
        """
        if image is None:
            return

        # 添加到历史记录（如果需要）
        if add_to_history:
            self.add_to_history(image)

        # 更新当前图像
        self.current_image = image
        if file_path:
            self.current_image_path = file_path

        # 转换为QImage
        if len(image.shape) == 3:  # 彩色图像
            height, width, channel = image.shape
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        else:  # 灰度图像
            height, width = image.shape
            q_image = QImage(image.data, width, height, width, QImage.Format_Grayscale8)

        # 显示图像
        pixmap = QPixmap.fromImage(q_image)

        # 缩放图像以适应显示区域
        self.image_display.setPixmap(pixmap.scaled(
            self.image_display.width(), self.image_display.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

        # 更新图像信息
        self.update_image_info()

    def update_image_info(self):
        """更新图像信息"""
        if self.current_image is None:
            return

        # 获取图像信息
        if len(self.current_image.shape) == 3:
            height, width, channels = self.current_image.shape
            depth = f"{channels}通道"
        else:
            height, width = self.current_image.shape
            depth = "灰度"

        # 更新状态栏
        self.statusBar().showMessage(f"图像大小: {width}x{height}, 类型: {depth}")

    def add_to_history(self, image):
        """添加图像到历史记录"""
        # 如果当前不是最新状态，删除后面的历史记录
        if self.history_index < len(self.image_history) - 1:
            self.image_history = self.image_history[:self.history_index + 1]

        # 添加新图像到历史记录
        self.image_history.append(image.copy())

        # 限制历史记录大小
        if len(self.image_history) > self.max_history:
            self.image_history.pop(0)

        # 更新索引
        self.history_index = len(self.image_history) - 1

    def undo(self):
        """撤销操作"""
        if self.history_index > 0:
            self.history_index -= 1
            self.current_image = self.image_history[self.history_index].copy()
            # 更新图像但不添加到历史记录
            self.update_image(self.current_image, add_to_history=False)
            self.statusBar().showMessage("已撤销")
        else:
            self.statusBar().showMessage("无法撤销")

    def redo(self):
        """重做操作"""
        if self.history_index < len(self.image_history) - 1:
            self.history_index += 1
            self.current_image = self.image_history[self.history_index].copy()
            # 更新图像但不添加到历史记录
            self.update_image(self.current_image, add_to_history=False)
            self.statusBar().showMessage("已重做")
        else:
            self.statusBar().showMessage("无法重做")

    def show_about(self):
        """显示关于对话框"""
        # 创建自定义的关于对话框
        about_box = QMessageBox(self)
        about_box.setWindowTitle("关于")
        about_box.setStyleSheet("""
            QMessageBox {
                background-color: #f8f8f8;
                min-width: 500px;
                min-height: 400px;
            }
            QLabel {
                color: #333333;
                text-align: center;
            }
            QPushButton {
                background-color: #4a86e8;
                color: white;
                border: none;
                padding: 5px 15px;
                border-radius: 3px;
            }
            QPushButton:hover {
                background-color: #3a76d8;
            }
        """)
        
        # 创建一个垂直布局用于自定义内容
        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignCenter)  # 设置整个布局居中对齐
        layout.setContentsMargins(20, 20, 20, 20)  # 添加边距
        
        # 添加标题
        title_label = QLabel("<h2 style='color: #2c3e50; text-align: center;'>数字图像处理系统</h2>")
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)
        
        # 添加版本和作者信息
        info_label = QLabel(
            "<div style='text-align: center; margin: 15px 0;'>"
            "<p style='font-size: 12pt; text-align: center;'>版本: 1.0</p>"
            "<p style='font-size: 12pt; text-align: center;'>作者: 蒲同学</p>"
            "<p style='font-size: 12pt; text-align: center;'>本系统实现了数字图像处理的基本功能和手写数字识别。</p>"
            "</div>"
        )
        info_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(info_label)
        
        # 添加打赏图片和标题
        tip_code_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "images", "tip_code.png")
        if os.path.exists(tip_code_path):
            # 创建打赏标题
            tip_title_label = QLabel("<p style='color: #e74c3c; font-size: 14pt; text-align: center;'>感谢您的支持！</p>")
            tip_title_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(tip_title_label)
            
            # 创建图片标签
            tip_image_label = QLabel()
            pixmap = QPixmap(tip_code_path)
            # 调整图片大小
            pixmap = pixmap.scaled(500, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            tip_image_label.setPixmap(pixmap)
            tip_image_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(tip_image_label)
        
        # 创建一个容器小部件来承载我们的自定义布局
        container = QWidget()
        container.setLayout(layout)
        
        # 设置对话框的布局
        about_box.layout().addWidget(container, 1, 1, 1, 2)  # 添加到QMessageBox的布局中
        
        # 设置对话框的固定大小
        about_box.setFixedSize(550, 600)
        
        # 显示对话框
        about_box.exec_()

    def resizeEvent(self, event):
        """窗口大小改变事件"""
        super().resizeEvent(event)

        # 更新图像显示
        if hasattr(self, 'image_display') and self.current_image is not None:
            # 转换为QImage
            if len(self.current_image.shape) == 3:  # 彩色图像
                height, width, channel = self.current_image.shape
                bytes_per_line = 3 * width
                q_image = QImage(self.current_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            else:  # 灰度图像
                height, width = self.current_image.shape
                q_image = QImage(self.current_image.data, width, height, width, QImage.Format_Grayscale8)

            # 显示图像
            pixmap = QPixmap.fromImage(q_image)

            # 缩放图像以适应显示区域
            self.image_display.setPixmap(pixmap.scaled(
                self.image_display.width(), self.image_display.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation
            ))
