"""
数字图像处理系统主程序入口
"""
import sys
from PyQt5.QtWidgets import QApplication
from gui.main_window import MainWindow

if __name__ == "__main__":
    # 创建应用程序
    app = QApplication(sys.argv)

    # 创建主窗口
    window = MainWindow()

    # 显示主窗口
    window.show()

    # 运行应用程序
    sys.exit(app.exec_())