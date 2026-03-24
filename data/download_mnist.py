"""
下载MNIST数据集并保存示例图像
"""
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
import urllib.request
import gzip
import struct
import array
import time
import pickle

# 设置环境变量，加速下载
os.environ['SKLEARN_SITE'] = 'https://mirror.pku.edu.cn/macab/scikit-learn/datasets/'
os.environ['SCIKIT_LEARN_DATA'] = './data'

# 尝试导入不同的方法加载MNIST
try:
    from sklearn.datasets import fetch_openml
    USE_SKLEARN = True
except:
    USE_SKLEARN = False

# MNIST数据集下载链接
MNIST_TRAIN_IMAGES_URL = 'http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz'
MNIST_TRAIN_LABELS_URL = 'http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz'
MNIST_TEST_IMAGES_URL = 'http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz'
MNIST_TEST_LABELS_URL = 'http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz'

# 备用链接（国内镜像）
MNIST_MIRROR_BASE = 'https://storage.googleapis.com/cvdf-datasets/mnist/'

def download_file(url, local_path):
    """下载文件到本地"""
    if os.path.exists(local_path):
        print(f"文件已存在: {local_path}")
        return

    print(f"下载文件: {url}")
    try:
        urllib.request.urlretrieve(url, local_path)
    except Exception as e:
        print(f"从主链接下载失败，尝试备用链接: {e}")
        try:
            mirror_url = MNIST_MIRROR_BASE + url.split('/')[-1]
            urllib.request.urlretrieve(mirror_url, local_path)
        except Exception as e2:
            print(f"从备用链接下载也失败: {e2}")
            raise

def load_mnist_from_files(data_dir='./data'):
    """从本地文件加载MNIST数据集"""
    # 创建数据目录
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    # 缓存文件路径
    cache_file = os.path.join(data_dir, 'mnist_data.pkl')

    # 如果缓存文件存在，直接加载
    if os.path.exists(cache_file):
        print("从缓存加载MNIST数据集...")
        with open(cache_file, 'rb') as f:
            return pickle.load(f)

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

    return X, y

def download_mnist(save_dir: str = 'mnist_data', num_examples: int = 100) -> None:
    """
    下载MNIST数据集并保存示例图像

    Args:
        save_dir: 保存目录
        num_examples: 每个数字保存的示例数量
    """
    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 下载MNIST数据集
    print("正在加载MNIST数据集...")

    try:
        # 首先尝试从本地文件加载
        X, y = load_mnist_from_files()
        print("成功从本地文件加载MNIST数据集")
    except Exception as e:
        print(f"从本地文件加载失败: {e}")

        if USE_SKLEARN:
            # 尝试使用sklearn加载
            try:
                print("尝试使用sklearn加载MNIST数据集...")
                mnist = fetch_openml('mnist_784', version=1, parser='auto')
                X, y = mnist.data, mnist.target
                X = np.array(X, dtype=np.float32)
                y = np.array(y, dtype=np.int32)
                print("成功使用sklearn加载MNIST数据集")
            except Exception as e:
                print(f"使用sklearn加载失败: {e}")
                raise
        else:
            print("无法加载MNIST数据集")
            raise

    # 为每个数字创建子目录
    for digit in range(10):
        digit_dir = os.path.join(save_dir, str(digit))
        if not os.path.exists(digit_dir):
            os.makedirs(digit_dir)

        # 获取该数字的索引
        indices = np.where(y == digit)[0]

        # 选择示例
        selected_indices = indices[:num_examples]

        # 保存示例图像
        for i, idx in enumerate(selected_indices):
            # 获取图像
            image = X[idx].reshape(28, 28)

            # 转换为0-255范围
            image = (image * 255).astype(np.uint8)

            # 保存图像
            image_path = os.path.join(digit_dir, f'{digit}_{i}.png')
            cv2.imwrite(image_path, image)

    print(f"已加载MNIST数据集并保存{num_examples}个示例图像到{save_dir}目录")


def create_test_images(save_dir: str = 'test_images', num_examples: int = 10) -> None:
    """
    创建测试图像

    Args:
        save_dir: 保存目录
        num_examples: 创建的测试图像数量
    """
    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 加载MNIST数据集
    print("正在加载MNIST数据集...")
    try:
        # 首先尝试从本地文件加载
        X, y = load_mnist_from_files()
        print("成功从本地文件加载MNIST数据集")
    except Exception as e:
        print(f"从本地文件加载失败: {e}")

        if USE_SKLEARN:
            # 尝试使用sklearn加载
            try:
                print("尝试使用sklearn加载MNIST数据集...")
                mnist = fetch_openml('mnist_784', version=1, parser='auto')
                X, y = mnist.data, mnist.target
                X = np.array(X, dtype=np.float32)
                y = np.array(y, dtype=np.int32)
                print("成功使用sklearn加载MNIST数据集")
            except Exception as e:
                print(f"使用sklearn加载失败: {e}")
                raise
        else:
            print("无法加载MNIST数据集")
            raise

    # 随机选择示例
    indices = np.random.choice(len(y), num_examples, replace=False)

    # 创建测试图像
    for i, idx in enumerate(indices):
        # 获取图像和标签
        image = X[idx].reshape(28, 28)
        label = y[idx]

        # 转换为0-255范围
        image = (image * 255).astype(np.uint8)

        # 保存图像
        image_path = os.path.join(save_dir, f'test_{i}_label_{label}.png')
        cv2.imwrite(image_path, image)

    print(f"已创建{num_examples}个测试图像到{save_dir}目录")


def create_digit_collage(save_dir: str = 'collage', num_per_digit: int = 5) -> None:
    """
    创建数字拼贴图

    Args:
        save_dir: 保存目录
        num_per_digit: 每个数字的示例数量
    """
    # 创建保存目录
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 加载MNIST数据集
    print("正在加载MNIST数据集...")
    try:
        # 首先尝试从本地文件加载
        X, y = load_mnist_from_files()
        print("成功从本地文件加载MNIST数据集")
    except Exception as e:
        print(f"从本地文件加载失败: {e}")

        if USE_SKLEARN:
            # 尝试使用sklearn加载
            try:
                print("尝试使用sklearn加载MNIST数据集...")
                mnist = fetch_openml('mnist_784', version=1, parser='auto')
                X, y = mnist.data, mnist.target
                X = np.array(X, dtype=np.float32)
                y = np.array(y, dtype=np.int32)
                print("成功使用sklearn加载MNIST数据集")
            except Exception as e:
                print(f"使用sklearn加载失败: {e}")
                raise
        else:
            print("无法加载MNIST数据集")
            raise

    # 创建拼贴图
    plt.figure(figsize=(15, 8))

    for digit in range(10):
        # 获取该数字的索引
        indices = np.where(y == digit)[0]

        # 随机选择示例
        selected_indices = np.random.choice(indices, num_per_digit, replace=False)

        # 绘制示例
        for i, idx in enumerate(selected_indices):
            plt.subplot(10, num_per_digit, digit * num_per_digit + i + 1)
            plt.imshow(X[idx].reshape(28, 28), cmap='gray')
            plt.title(f'Digit: {digit}')
            plt.axis('off')

    plt.tight_layout()

    # 保存拼贴图
    collage_path = os.path.join(save_dir, 'digit_collage.png')
    plt.savefig(collage_path, dpi=300)
    plt.close()

    print(f"已创建数字拼贴图到{collage_path}")


if __name__ == '__main__':
    # 下载MNIST数据集并保存示例图像
    download_mnist()

    # 创建测试图像
    create_test_images()

    # 创建数字拼贴图
    create_digit_collage()
