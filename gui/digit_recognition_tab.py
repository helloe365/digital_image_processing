"""
手写数字识别选项卡模块
"""
import os
import cv2
import numpy as np
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
                           QSlider, QComboBox, QGroupBox, QFormLayout, QSpinBox,
                           QDoubleSpinBox, QCheckBox, QMessageBox, QTabWidget,
                           QFileDialog, QListWidget, QProgressBar, QTextEdit, QApplication)
from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot, QThread
from PyQt5.QtGui import QPixmap, QImage

from digit_recognition.preprocessing import (
    preprocess_image,
    extract_digits,
    normalize_digit,
    augment_data
)
from digit_recognition.feature_extraction import (
    extract_hog_features,
    extract_histogram_features,
    extract_zoning_features,
    extract_contour_features,
    extract_moment_features,
    combine_features
)
from digit_recognition.classifier import DigitClassifier
from digit_recognition.evaluation import (
    plot_confusion_matrix,
    plot_classification_report,
    plot_misclassified_examples
)


class TrainingThread(QThread):
    """训练线程类"""

    # 定义信号
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal(float, dict, object, object, object, object, object)
    error_signal = pyqtSignal(str)

    def __init__(self, classifier, X, y, test_size=0.2):
        super().__init__()
        self.classifier = classifier
        self.X = X
        self.y = y
        self.test_size = test_size

    def run(self):
        """运行线程"""
        try:
            # 更新进度
            self.progress_signal.emit(10)

            # 划分训练集和测试集
            from sklearn.model_selection import train_test_split
            X_train, X_test, y_train, y_test = train_test_split(
                self.X, self.y, test_size=self.test_size, random_state=42, stratify=self.y)

            # 更新进度
            self.progress_signal.emit(30)

            # 训练分类器
            accuracy, report = self.classifier.train(self.X, self.y, self.test_size)

            # 更新进度
            self.progress_signal.emit(70)

            # 获取测试集预测结果
            y_pred = self.classifier.predict(X_test)

            # 计算混淆矩阵
            from sklearn.metrics import confusion_matrix
            conf_matrix = confusion_matrix(y_test, y_pred)

            # 获取特征重要性（如果分类器支持）
            feature_importance = None
            if hasattr(self.classifier.classifier, 'feature_importances_'):
                feature_importance = self.classifier.classifier.feature_importances_

            # 更新进度
            self.progress_signal.emit(100)

            # 发送完成信号
            self.finished_signal.emit(accuracy, report, X_test, y_test, y_pred, conf_matrix, feature_importance)
        except Exception as e:
            # 发送错误信号
            self.error_signal.emit(str(e))


class DigitRecognitionTab(QWidget):
    """手写数字识别选项卡类"""

    def __init__(self, parent=None):
        super().__init__(parent)

        # 保存对主窗口的引用
        self.main_window = parent

        # 保存数据和分类器
        self.X_train = None
        self.y_train = None
        self.classifier = None
        self.digits = None
        self.digit_images = None

        # 初始化UI
        self.init_ui()

        # 延迟一点时间后尝试加载已保存的模型
        # 使用QTimer确保UI已完全初始化
        from PyQt5.QtCore import QTimer
        QTimer.singleShot(100, self.try_load_saved_model)

    def init_ui(self):
        """初始化UI"""
        # 创建主布局
        main_layout = QVBoxLayout(self)

        # 创建选项卡部件
        tab_widget = QTabWidget()
        main_layout.addWidget(tab_widget)

        # 创建训练选项卡
        training_tab = QWidget()
        tab_widget.addTab(training_tab, "训练")

        # 创建识别选项卡
        recognition_tab = QWidget()
        tab_widget.addTab(recognition_tab, "识别")

        # 设置训练选项卡
        self.setup_training_tab(training_tab)

        # 设置识别选项卡
        self.setup_recognition_tab(recognition_tab)

    def setup_training_tab(self, tab):
        """设置训练选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)

        # 创建数据加载组
        data_group = QGroupBox("数据加载")
        data_layout = QVBoxLayout(data_group)

        # 加载MNIST数据按钮
        self.load_mnist_btn = QPushButton("加载MNIST数据")
        self.load_mnist_btn.clicked.connect(self.on_load_mnist)
        data_layout.addWidget(self.load_mnist_btn)

        # 加载自定义数据按钮
        self.load_custom_btn = QPushButton("加载自定义数据")
        self.load_custom_btn.clicked.connect(self.on_load_custom)
        data_layout.addWidget(self.load_custom_btn)

        # 数据信息标签
        self.data_info_label = QLabel("未加载数据")
        data_layout.addWidget(self.data_info_label)

        # 创建特征提取组
        feature_group = QGroupBox("特征提取")
        feature_layout = QFormLayout(feature_group)

        # 特征类型复选框
        self.hog_check = QCheckBox("HOG特征")
        self.hog_check.setChecked(True)
        feature_layout.addRow(self.hog_check)

        self.histogram_check = QCheckBox("直方图特征")
        feature_layout.addRow(self.histogram_check)

        self.zoning_check = QCheckBox("分区特征")
        feature_layout.addRow(self.zoning_check)

        self.contour_check = QCheckBox("轮廓特征")
        feature_layout.addRow(self.contour_check)

        self.moment_check = QCheckBox("矩特征")
        feature_layout.addRow(self.moment_check)

        # 创建分类器组
        classifier_group = QGroupBox("分类器")
        classifier_layout = QFormLayout(classifier_group)

        # 分类器类型下拉框
        self.classifier_combo = QComboBox()
        self.classifier_combo.addItem("K近邻 (KNN)", "knn")
        self.classifier_combo.addItem("支持向量机 (SVM)", "svm")
        self.classifier_combo.addItem("随机森林 (RF)", "rf")
        self.classifier_combo.addItem("多层感知机 (MLP)", "mlp")
        classifier_layout.addRow("分类器:", self.classifier_combo)

        # 测试集比例
        self.test_size_spin = QDoubleSpinBox()
        self.test_size_spin.setRange(0.1, 0.5)
        self.test_size_spin.setValue(0.2)
        self.test_size_spin.setSingleStep(0.05)
        classifier_layout.addRow("测试集比例:", self.test_size_spin)

        # 训练按钮
        self.train_btn = QPushButton("训练分类器")
        self.train_btn.clicked.connect(self.on_train)
        classifier_layout.addRow("", self.train_btn)

        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        classifier_layout.addRow("进度:", self.progress_bar)

        # 训练结果文本框
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)

        # 添加所有组到布局
        layout.addWidget(data_group)
        layout.addWidget(feature_group)
        layout.addWidget(classifier_group)
        layout.addWidget(self.result_text)

    def setup_recognition_tab(self, tab):
        """设置识别选项卡"""
        # 创建布局
        layout = QVBoxLayout(tab)

        # 创建图像加载组
        image_group = QGroupBox("图像加载")
        image_layout = QHBoxLayout(image_group)

        # 打开图像按钮
        self.open_image_btn = QPushButton("打开图像")
        self.open_image_btn.clicked.connect(self.on_open_image)
        image_layout.addWidget(self.open_image_btn)

        # 使用当前图像按钮
        self.use_current_btn = QPushButton("使用当前图像")
        self.use_current_btn.clicked.connect(self.on_use_current)
        image_layout.addWidget(self.use_current_btn)

        # 创建预处理组
        preprocess_group = QGroupBox("预处理")
        preprocess_layout = QVBoxLayout(preprocess_group)

        # 预处理按钮
        self.preprocess_btn = QPushButton("预处理图像")
        self.preprocess_btn.clicked.connect(self.on_preprocess)
        preprocess_layout.addWidget(self.preprocess_btn)

        # 提取数字按钮
        self.extract_digits_btn = QPushButton("提取数字")
        self.extract_digits_btn.clicked.connect(self.on_extract_digits)
        preprocess_layout.addWidget(self.extract_digits_btn)

        # 创建识别组
        recognition_group = QGroupBox("识别")
        recognition_layout = QVBoxLayout(recognition_group)

        # 识别按钮
        self.recognize_btn = QPushButton("识别数字")
        self.recognize_btn.clicked.connect(self.on_recognize)
        recognition_layout.addWidget(self.recognize_btn)

        # 识别结果标签
        self.recognition_result_label = QLabel("识别结果: ")
        recognition_layout.addWidget(self.recognition_result_label)

        # 识别结果显示框
        self.recognition_result_display = QTextEdit()
        self.recognition_result_display.setReadOnly(True)
        self.recognition_result_display.setStyleSheet("background-color: black; color: white; font-size: 14px;")
        self.recognition_result_display.setMinimumHeight(150)
        recognition_layout.addWidget(self.recognition_result_display)

        # 添加所有组到布局
        layout.addWidget(image_group)
        layout.addWidget(preprocess_group)
        layout.addWidget(recognition_group)

        # 添加弹性空间
        layout.addStretch(1)

    def on_load_mnist(self):
        """加载MNIST数据"""
        try:
            # 导入必要的模块
            import sys
            import os
            import pickle
            import gzip
            import struct
            import array
            import urllib.request
            from PyQt5.QtWidgets import QApplication

            # 显示加载中消息
            self.data_info_label.setText("正在加载MNIST数据...")
            QApplication.processEvents()

            # 数据目录
            data_dir = './data'

            # 缓存文件路径
            cache_file = os.path.join(data_dir, 'mnist_data.pkl')

            # 尝试从缓存加载
            if os.path.exists(cache_file):
                self.data_info_label.setText("从缓存加载MNIST数据...")
                QApplication.processEvents()

                with open(cache_file, 'rb') as f:
                    X, y = pickle.load(f)

                self.data_info_label.setText("成功从缓存加载MNIST数据")
            else:
                # 尝试从本地文件加载
                self.data_info_label.setText("尝试从本地文件加载MNIST数据...")
                QApplication.processEvents()

                try:
                    # 创建数据目录
                    if not os.path.exists(data_dir):
                        os.makedirs(data_dir)

                    # MNIST数据集下载链接
                    MNIST_TRAIN_IMAGES_URL = 'http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz'
                    MNIST_TRAIN_LABELS_URL = 'http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz'
                    MNIST_TEST_IMAGES_URL = 'http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz'
                    MNIST_TEST_LABELS_URL = 'http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz'

                    # 备用链接（国内镜像）
                    MNIST_MIRROR_BASE = 'https://storage.googleapis.com/cvdf-datasets/mnist/'

                    # 下载文件函数
                    def download_file(url, local_path):
                        if os.path.exists(local_path):
                            self.data_info_label.setText(f"文件已存在: {local_path}")
                            QApplication.processEvents()
                            return

                        self.data_info_label.setText(f"下载文件: {url}")
                        QApplication.processEvents()

                        try:
                            urllib.request.urlretrieve(url, local_path)
                        except Exception as e:
                            self.data_info_label.setText(f"从主链接下载失败，尝试备用链接")
                            QApplication.processEvents()

                            try:
                                mirror_url = MNIST_MIRROR_BASE + url.split('/')[-1]
                                urllib.request.urlretrieve(mirror_url, local_path)
                            except Exception as e2:
                                raise Exception(f"从备用链接下载也失败: {e2}")

                    # 下载文件
                    train_images_path = os.path.join(data_dir, 'train-images-idx3-ubyte.gz')
                    train_labels_path = os.path.join(data_dir, 'train-labels-idx1-ubyte.gz')
                    test_images_path = os.path.join(data_dir, 't10k-images-idx3-ubyte.gz')
                    test_labels_path = os.path.join(data_dir, 't10k-labels-idx1-ubyte.gz')

                    download_file(MNIST_TRAIN_IMAGES_URL, train_images_path)
                    download_file(MNIST_TRAIN_LABELS_URL, train_labels_path)
                    download_file(MNIST_TEST_IMAGES_URL, test_images_path)
                    download_file(MNIST_TEST_LABELS_URL, test_labels_path)

                    # 解析文件
                    self.data_info_label.setText("解析MNIST数据文件...")
                    QApplication.processEvents()

                    with gzip.open(train_images_path, 'rb') as f:
                        magic, size, rows, cols = struct.unpack(">IIII", f.read(16))
                        train_images = np.array(array.array("B", f.read()), dtype=np.float32)
                        train_images = train_images.reshape(size, rows * cols)

                    with gzip.open(train_labels_path, 'rb') as f:
                        magic, size = struct.unpack(">II", f.read(8))
                        train_labels = np.array(array.array("B", f.read()), dtype=np.int32)

                    with gzip.open(test_images_path, 'rb') as f:
                        magic, size, rows, cols = struct.unpack(">IIII", f.read(16))
                        test_images = np.array(array.array("B", f.read()), dtype=np.float32)
                        test_images = test_images.reshape(size, rows * cols)

                    with gzip.open(test_labels_path, 'rb') as f:
                        magic, size = struct.unpack(">II", f.read(8))
                        test_labels = np.array(array.array("B", f.read()), dtype=np.int32)

                    # 合并训练集和测试集
                    X = np.vstack([train_images, test_images])
                    y = np.hstack([train_labels, test_labels])

                    # 归一化到[0, 1]
                    X = X / 255.0

                    # 保存到缓存
                    with open(cache_file, 'wb') as f:
                        pickle.dump((X, y), f)

                    self.data_info_label.setText("成功从本地文件加载MNIST数据")

                except Exception as e:
                    # 如果从本地文件加载失败，尝试使用sklearn加载
                    self.data_info_label.setText("尝试使用sklearn加载MNIST数据...")
                    QApplication.processEvents()

                    try:
                        from sklearn.datasets import fetch_openml

                        # 设置环境变量，加速下载
                        os.environ['SKLEARN_SITE'] = 'https://mirror.pku.edu.cn/macab/scikit-learn/datasets/'
                        os.environ['SCIKIT_LEARN_DATA'] = './data'

                        mnist = fetch_openml('mnist_784', version=1, parser='auto')
                        X, y = mnist.data, mnist.target
                        X = np.array(X, dtype=np.float32)
                        y = np.array(y, dtype=np.int32)

                        # 保存到缓存
                        with open(cache_file, 'wb') as f:
                            pickle.dump((X, y), f)

                        self.data_info_label.setText("成功使用sklearn加载MNIST数据")
                    except Exception as e2:
                        raise Exception(f"所有加载方法都失败: {e2}")

            # 将数据转换为numpy数组
            self.X_train = X
            self.y_train = y

            # 限制数据量以加快训练速度
            # 注释：原始MNIST数据集包含60,000个训练样本和10,000个测试样本，总共70,000个样本
            # 可以根据计算机性能调整样本数量
            max_samples = 45000  # 可以增加这个值或设为None以使用全部数据
            if max_samples is not None and len(self.X_train) > max_samples:
                indices = np.random.choice(len(self.X_train), max_samples, replace=False)
                self.X_train = self.X_train[indices]
                self.y_train = self.y_train[indices]

            # 更新数据信息
            self.data_info_label.setText(f"已加载MNIST数据: {len(self.X_train)}个样本")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载MNIST数据时出错: {str(e)}")

    def on_load_custom(self):
        """加载自定义数据"""
        # 选择目录
        directory = QFileDialog.getExistingDirectory(self, "选择数据目录")

        if not directory:
            return

        try:
            # 初始化数据列表
            X = []
            y = []

            # 遍历目录
            for digit in range(10):
                digit_dir = os.path.join(directory, str(digit))

                if not os.path.exists(digit_dir):
                    continue

                # 遍历数字目录中的图像
                for filename in os.listdir(digit_dir):
                    if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        # 读取图像
                        image_path = os.path.join(digit_dir, filename)
                        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

                        if image is None:
                            continue

                        # 调整大小
                        image = cv2.resize(image, (28, 28))

                        # 归一化
                        image = image.astype(np.float32) / 255.0

                        # 添加到数据列表
                        X.append(image.flatten())
                        y.append(digit)

            if not X:
                QMessageBox.warning(self, "警告", "未找到有效的图像数据")
                return

            # 转换为numpy数组
            self.X_train = np.array(X, dtype=np.float32)
            self.y_train = np.array(y, dtype=np.int32)

            # 更新数据信息
            self.data_info_label.setText(f"已加载自定义数据: {len(self.X_train)}个样本")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"加载自定义数据时出错: {str(e)}")

    def on_train(self):
        """训练分类器"""
        if self.X_train is None or self.y_train is None:
            QMessageBox.warning(self, "警告", "请先加载数据")
            return

        try:
            # 获取特征类型
            feature_types = []
            if self.hog_check.isChecked():
                feature_types.append("hog")
            if self.histogram_check.isChecked():
                feature_types.append("histogram")
            if self.zoning_check.isChecked():
                feature_types.append("zoning")
            if self.contour_check.isChecked():
                feature_types.append("contour")
            if self.moment_check.isChecked():
                feature_types.append("moment")

            if not feature_types:
                QMessageBox.warning(self, "警告", "请至少选择一种特征类型")
                return

            # 提取特征
            self.result_text.append("正在提取特征...")
            QApplication.processEvents()

            # 重塑图像
            images = self.X_train.reshape(-1, 28, 28)

            # 提取特征
            features_list = []

            for feature_type in feature_types:
                if feature_type == "hog":
                    features = np.array([extract_hog_features(img) for img in images])
                    features_list.append(features)
                elif feature_type == "histogram":
                    features = np.array([extract_histogram_features(img) for img in images])
                    features_list.append(features)
                elif feature_type == "zoning":
                    features = np.array([extract_zoning_features(img) for img in images])
                    features_list.append(features)
                elif feature_type == "contour":
                    features = np.array([extract_contour_features(img) for img in images])
                    features_list.append(features)
                elif feature_type == "moment":
                    features = np.array([extract_moment_features(img) for img in images])
                    features_list.append(features)

            # 组合特征
            if len(features_list) > 1:
                X = np.hstack(features_list)
            else:
                X = features_list[0]

            # 创建分类器
            classifier_type = self.classifier_combo.currentData()
            self.classifier = DigitClassifier(classifier_type)

            # 获取测试集比例
            test_size = self.test_size_spin.value()

            # 创建并启动训练线程
            self.training_thread = TrainingThread(self.classifier, X, self.y_train, test_size)
            self.training_thread.progress_signal.connect(self.update_progress)
            self.training_thread.finished_signal.connect(self.on_training_finished)
            self.training_thread.error_signal.connect(self.on_training_error)
            self.training_thread.start()

            # 禁用训练按钮
            self.train_btn.setEnabled(False)
            self.result_text.append("正在训练分类器...")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"训练分类器时出错: {str(e)}")

    def update_progress(self, value):
        """更新进度条"""
        self.progress_bar.setValue(value)

    def on_training_finished(self, accuracy, report, X_test=None, y_test=None, y_pred=None, conf_matrix=None, feature_importance=None):
        """训练完成回调"""
        # 启用训练按钮
        self.train_btn.setEnabled(True)

        # 显示训练结果
        self.result_text.append(f"训练完成！测试集准确率: {accuracy:.4f}")
        self.result_text.append("\n分类报告:")

        # 格式化分类报告
        for label, metrics in report.items():
            if isinstance(metrics, dict):
                self.result_text.append(f"类别 {label}:")
                for metric_name, value in metrics.items():
                    if isinstance(value, float):
                        self.result_text.append(f"  {metric_name}: {value:.4f}")
                    else:
                        self.result_text.append(f"  {metric_name}: {value}")
            else:
                if isinstance(metrics, float):
                    self.result_text.append(f"{label}: {metrics:.4f}")
                else:
                    self.result_text.append(f"{label}: {metrics}")

        # 保存模型
        try:
            # 创建models目录（如果不存在）
            models_dir = os.path.join(os.getcwd(), 'models')
            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            # 构建模型保存路径
            model_path = os.path.join(models_dir, f'digit_classifier_{self.classifier.classifier_type}.pkl')

            # 保存模型
            self.classifier.save_model(model_path)

            self.result_text.append(f"\n模型已保存到: {model_path}")
        except Exception as e:
            self.result_text.append(f"\n保存模型时出错: {str(e)}")

        # 显示可视化结果
        self.result_text.append("\n正在生成可视化结果...")
        QApplication.processEvents()

        try:
            # 1. 绘制混淆矩阵
            if conf_matrix is not None:
                self.result_text.append("绘制混淆矩阵...")
                QApplication.processEvents()

                # 类别名称
                class_names = [str(i) for i in range(10)]

                # 绘制混淆矩阵
                from digit_recognition.evaluation import plot_confusion_matrix
                plot_confusion_matrix(y_test, y_pred, class_names=class_names)

            # 2. 绘制分类报告
            self.result_text.append("绘制分类报告...")
            QApplication.processEvents()

            from digit_recognition.evaluation import plot_classification_report
            plot_classification_report(report)

            # 3. 绘制错误分类的样本
            if X_test is not None and y_test is not None and y_pred is not None:
                self.result_text.append("绘制错误分类的样本...")
                QApplication.processEvents()

                # 重塑图像
                if len(X_test.shape) == 2 and X_test.shape[1] > 28:
                    # 假设是展平的图像
                    X_images = X_test.reshape(-1, 28, 28)
                else:
                    X_images = X_test

                from digit_recognition.evaluation import plot_misclassified_examples
                plot_misclassified_examples(X_images, y_test, y_pred, n_examples=10)

            # 4. 绘制特征重要性（如果有）
            if feature_importance is not None:
                self.result_text.append("绘制特征重要性...")
                QApplication.processEvents()

                from digit_recognition.evaluation import plot_feature_importance

                # 创建特征名称
                feature_names = []
                for i, feature_type in enumerate(self.get_selected_feature_types()):
                    if feature_type == "hog":
                        feature_names.extend([f"HOG_{j}" for j in range(len(feature_importance) // len(self.get_selected_feature_types()))])
                    elif feature_type == "histogram":
                        feature_names.extend([f"Hist_{j}" for j in range(len(feature_importance) // len(self.get_selected_feature_types()))])
                    elif feature_type == "zoning":
                        feature_names.extend([f"Zone_{j}" for j in range(len(feature_importance) // len(self.get_selected_feature_types()))])
                    elif feature_type == "contour":
                        feature_names.extend([f"Contour_{j}" for j in range(len(feature_importance) // len(self.get_selected_feature_types()))])
                    elif feature_type == "moment":
                        feature_names.extend([f"Moment_{j}" for j in range(len(feature_importance) // len(self.get_selected_feature_types()))])

                # 如果特征名称数量不匹配，使用默认名称
                if len(feature_names) != len(feature_importance):
                    feature_names = [f"特征_{i}" for i in range(len(feature_importance))]

                plot_feature_importance(feature_importance, feature_names)

            # 5. 绘制学习曲线（需要额外计算）
            self.result_text.append("绘制学习曲线...")
            QApplication.processEvents()

            # 计算学习曲线
            from sklearn.model_selection import learning_curve
            import numpy as np

            # 获取训练集大小
            train_sizes = np.linspace(0.1, 1.0, 5)

            # 计算学习曲线
            train_sizes, train_scores, test_scores = learning_curve(
                self.classifier.classifier,
                self.X_train,
                self.y_train,
                train_sizes=train_sizes,
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )

            # 绘制学习曲线
            from digit_recognition.evaluation import plot_learning_curve
            plot_learning_curve(train_sizes, train_scores, test_scores)

            self.result_text.append("可视化结果生成完成！")

        except Exception as e:
            self.result_text.append(f"生成可视化结果时出错: {str(e)}")
            import traceback
            self.result_text.append(traceback.format_exc())

    def get_selected_feature_types(self):
        """获取选中的特征类型"""
        feature_types = []
        if self.hog_check.isChecked():
            feature_types.append("hog")
        if self.histogram_check.isChecked():
            feature_types.append("histogram")
        if self.zoning_check.isChecked():
            feature_types.append("zoning")
        if self.contour_check.isChecked():
            feature_types.append("contour")
        if self.moment_check.isChecked():
            feature_types.append("moment")
        return feature_types

    def on_training_error(self, error_msg):
        """训练错误回调"""
        # 启用训练按钮
        self.train_btn.setEnabled(True)

        # 显示错误信息
        QMessageBox.critical(self, "错误", f"训练分类器时出错: {error_msg}")

    def try_load_saved_model(self):
        """尝试加载已保存的模型"""
        # 模型目录
        models_dir = os.path.join(os.getcwd(), 'models')

        # 如果目录不存在，直接返回
        if not os.path.exists(models_dir):
            return

        # 获取所有模型文件
        model_files = [f for f in os.listdir(models_dir) if f.startswith('digit_classifier_') and f.endswith('.pkl')]

        if not model_files:
            return

        # 尝试加载最新的模型（按文件修改时间排序）
        model_files.sort(key=lambda x: os.path.getmtime(os.path.join(models_dir, x)), reverse=True)
        latest_model = model_files[0]

        try:
            # 加载模型
            from digit_recognition.classifier import DigitClassifier
            model_path = os.path.join(models_dir, latest_model)
            self.classifier = DigitClassifier.load_model(model_path)

            # 更新UI
            if hasattr(self, 'result_text'):
                self.result_text.append(f"已加载模型: {model_path}")

            # 如果有分类器下拉框，设置为对应的分类器类型
            if hasattr(self, 'classifier_combo'):
                # 查找对应的索引
                for i in range(self.classifier_combo.count()):
                    if self.classifier_combo.itemData(i) == self.classifier.classifier_type:
                        self.classifier_combo.setCurrentIndex(i)
                        break
        except Exception as e:
            print(f"加载模型时出错: {str(e)}")

    def on_open_image(self):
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
                image = cv2.imread(file_path)

                if image is None:
                    QMessageBox.warning(self, "警告", "无法读取图像")
                    return

                # 转换为RGB
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # 更新主窗口图像
                self.main_window.update_image(image)
            except Exception as e:
                QMessageBox.critical(self, "错误", f"打开图像时出错: {str(e)}")

    def on_use_current(self):
        """使用当前图像"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "当前没有图像")
            return

    def on_preprocess(self):
        """预处理图像"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        try:
            # 预处理图像
            preprocessed = preprocess_image(self.main_window.current_image)

            # 转换为显示格式
            display_image = (preprocessed * 255).astype(np.uint8)

            # 更新图像
            self.main_window.update_image(display_image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"预处理图像时出错: {str(e)}")

    def on_extract_digits(self):
        """提取数字"""
        if self.main_window.current_image is None:
            QMessageBox.warning(self, "警告", "请先打开一张图像")
            return

        try:
            # 提取数字
            self.digits = extract_digits(self.main_window.current_image)

            if not self.digits:
                QMessageBox.warning(self, "警告", "未检测到数字")
                return

            # 提取数字图像
            self.digit_images = [digit[0] for digit in self.digits]

            # 显示提取的数字
            from utils.visualization import show_images
            show_images(self.digit_images, titles=[f"数字 {i}" for i in range(len(self.digit_images))])

            QMessageBox.information(self, "提取数字", f"成功提取 {len(self.digits)} 个数字")
        except Exception as e:
            QMessageBox.critical(self, "错误", f"提取数字时出错: {str(e)}")

    def on_recognize(self):
        """识别数字"""
        if self.classifier is None:
            QMessageBox.warning(self, "警告", "请先训练分类器")
            return

        if self.digit_images is None or not self.digit_images:
            QMessageBox.warning(self, "警告", "请先提取数字")
            return

        try:
            # 归一化数字图像
            normalized_digits = [normalize_digit(img) for img in self.digit_images]

            # 提取特征
            features_list = []

            # 获取特征类型
            feature_types = []
            if self.hog_check.isChecked():
                feature_types.append("hog")
            if self.histogram_check.isChecked():
                feature_types.append("histogram")
            if self.zoning_check.isChecked():
                feature_types.append("zoning")
            if self.contour_check.isChecked():
                feature_types.append("contour")
            if self.moment_check.isChecked():
                feature_types.append("moment")

            for digit in normalized_digits:
                digit_features = []

                for feature_type in feature_types:
                    if feature_type == "hog":
                        features = extract_hog_features(digit)
                        digit_features.append(features)
                    elif feature_type == "histogram":
                        features = extract_histogram_features(digit)
                        digit_features.append(features)
                    elif feature_type == "zoning":
                        features = extract_zoning_features(digit)
                        digit_features.append(features)
                    elif feature_type == "contour":
                        features = extract_contour_features(digit)
                        digit_features.append(features)
                    elif feature_type == "moment":
                        features = extract_moment_features(digit)
                        digit_features.append(features)

                # 组合特征
                if len(digit_features) > 1:
                    combined = np.hstack(digit_features)
                else:
                    combined = digit_features[0]

                features_list.append(combined)

            # 转换为numpy数组
            X = np.array(features_list)

            # 预测
            predictions = self.classifier.predict(X)

            # 更新识别结果标签
            self.recognition_result_label.setText(f"识别结果: {len(predictions)}个数字")

            # 格式化识别结果，每行最多25个数字，用空格分隔
            formatted_result = ""
            for i, pred in enumerate(predictions):
                formatted_result += str(pred) + " "
                # 每25个数字换行
                if (i + 1) % 25 == 0 and i < len(predictions) - 1:
                    formatted_result += "\n"

            # 显示结果在黑色文本框中
            self.recognition_result_display.setText(formatted_result)

            # 在图像上标注结果
            if self.main_window.current_image is not None:
                image = self.main_window.current_image.copy()

                for (digit, (x, y, w, h)), prediction in zip(self.digits, predictions):
                    # 在图像上绘制边界框和预测结果
                    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    cv2.putText(image, str(prediction), (x, y - 10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # 更新图像
                self.main_window.update_image(image)
        except Exception as e:
            QMessageBox.critical(self, "错误", f"识别数字时出错: {str(e)}")
