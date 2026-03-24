"""
评估模块
"""
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Any
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, 
                         class_names: List[str] = None, 
                         figsize: Tuple[int, int] = (10, 8),
                         cmap: str = 'Blues') -> None:
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        class_names: 类别名称
        figsize: 图像大小
        cmap: 颜色映射
    """
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    
    # 如果未提供类别名称，则使用数字
    if class_names is None:
        class_names = [str(i) for i in range(len(np.unique(y_true)))]
    
    # 创建图像
    plt.figure(figsize=figsize)
    
    # 绘制热图
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, 
               xticklabels=class_names, yticklabels=class_names)
    
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.tight_layout()
    plt.show()


def plot_classification_report(report: Dict[str, Any], figsize: Tuple[int, int] = (10, 8)) -> None:
    """
    绘制分类报告
    
    Args:
        report: 分类报告字典
        figsize: 图像大小
    """
    # 提取类别和指标
    classes = []
    precision = []
    recall = []
    f1_score = []
    
    for key, value in report.items():
        if key not in ['accuracy', 'macro avg', 'weighted avg']:
            classes.append(key)
            precision.append(value['precision'])
            recall.append(value['recall'])
            f1_score.append(value['f1-score'])
    
    # 创建图像
    plt.figure(figsize=figsize)
    
    # 设置x轴位置
    x = np.arange(len(classes))
    width = 0.25
    
    # 绘制柱状图
    plt.bar(x - width, precision, width, label='Precision')
    plt.bar(x, recall, width, label='Recall')
    plt.bar(x + width, f1_score, width, label='F1-score')
    
    plt.xlabel('类别')
    plt.ylabel('得分')
    plt.title('分类报告')
    plt.xticks(x, classes)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_misclassified_examples(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, 
                              n_examples: int = 10, figsize: Tuple[int, int] = (15, 8)) -> None:
    """
    绘制错误分类的样本
    
    Args:
        X: 特征矩阵（图像）
        y_true: 真实标签
        y_pred: 预测标签
        n_examples: 显示的样本数量
        figsize: 图像大小
    """
    # 找到错误分类的样本
    misclassified = np.where(y_true != y_pred)[0]
    
    # 如果没有错误分类的样本，则返回
    if len(misclassified) == 0:
        print("没有错误分类的样本")
        return
    
    # 选择要显示的样本
    n_examples = min(n_examples, len(misclassified))
    indices = np.random.choice(misclassified, n_examples, replace=False)
    
    # 创建图像
    fig, axes = plt.subplots(1, n_examples, figsize=figsize)
    
    # 如果只有一个样本，确保axes是数组
    if n_examples == 1:
        axes = [axes]
    
    # 绘制每个样本
    for i, idx in enumerate(indices):
        # 获取图像
        image = X[idx]
        
        # 如果图像是一维的，则重塑为二维
        if len(image.shape) == 1:
            # 假设图像是正方形的
            size = int(np.sqrt(image.shape[0]))
            image = image.reshape(size, size)
        
        # 显示图像
        axes[i].imshow(image, cmap='gray')
        axes[i].set_title(f'真实: {y_true[idx]}\n预测: {y_pred[idx]}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def plot_learning_curve(train_sizes: np.ndarray, train_scores: np.ndarray, 
                       test_scores: np.ndarray, figsize: Tuple[int, int] = (10, 6)) -> None:
    """
    绘制学习曲线
    
    Args:
        train_sizes: 训练集大小
        train_scores: 训练集得分
        test_scores: 测试集得分
        figsize: 图像大小
    """
    # 计算平均值和标准差
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    # 创建图像
    plt.figure(figsize=figsize)
    
    # 绘制学习曲线
    plt.plot(train_sizes, train_mean, 'o-', color='r', label='训练集得分')
    plt.plot(train_sizes, test_mean, 'o-', color='g', label='测试集得分')
    
    # 绘制填充区域（标准差）
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, 
                    alpha=0.1, color='r')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, 
                    alpha=0.1, color='g')
    
    plt.xlabel('训练样本数量')
    plt.ylabel('得分')
    plt.title('学习曲线')
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(feature_importance: np.ndarray, feature_names: List[str] = None,
                          figsize: Tuple[int, int] = (12, 8)) -> None:
    """
    绘制特征重要性
    
    Args:
        feature_importance: 特征重要性
        feature_names: 特征名称
        figsize: 图像大小
    """
    # 如果未提供特征名称，则使用索引
    if feature_names is None:
        feature_names = [f'特征 {i}' for i in range(len(feature_importance))]
    
    # 创建图像
    plt.figure(figsize=figsize)
    
    # 排序特征重要性
    indices = np.argsort(feature_importance)
    
    # 绘制条形图
    plt.barh(range(len(indices)), feature_importance[indices], align='center')
    plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
    
    plt.xlabel('特征重要性')
    plt.ylabel('特征')
    plt.title('特征重要性')
    plt.tight_layout()
    plt.show()
