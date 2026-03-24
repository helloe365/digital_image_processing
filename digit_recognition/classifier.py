"""
分类器模块
"""
import numpy as np
import pickle
import os
from typing import Tuple, List, Optional, Union, Any
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class DigitClassifier:
    """
    手写数字分类器
    """
    
    def __init__(self, classifier_type: str = 'svm'):
        """
        初始化分类器
        
        Args:
            classifier_type: 分类器类型，可选'knn', 'svm', 'rf', 'mlp'
        """
        self.classifier_type = classifier_type
        self.classifier = None
        self.scaler = StandardScaler()
        self.is_trained = False
    
    def _create_classifier(self) -> Any:
        """
        创建分类器实例
        
        Returns:
            分类器实例
        """
        if self.classifier_type == 'knn':
            return KNeighborsClassifier(n_neighbors=5, weights='distance')
        
        elif self.classifier_type == 'svm':
            return SVC(kernel='rbf', C=10, gamma='scale', probability=True)
        
        elif self.classifier_type == 'rf':
            return RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
        
        elif self.classifier_type == 'mlp':
            return MLPClassifier(hidden_layer_sizes=(100, 100), max_iter=1000, 
                               alpha=0.0001, solver='adam', random_state=42)
        
        else:
            raise ValueError(f"不支持的分类器类型: {self.classifier_type}")
    
    def train(self, X: np.ndarray, y: np.ndarray, 
             test_size: float = 0.2, random_state: int = 42) -> Tuple[float, dict]:
        """
        训练分类器
        
        Args:
            X: 特征矩阵
            y: 标签向量
            test_size: 测试集比例
            random_state: 随机种子
            
        Returns:
            (测试集准确率, 分类报告)
        """
        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y)
        
        # 特征缩放
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 创建分类器
        self.classifier = self._create_classifier()
        
        # 训练分类器
        self.classifier.fit(X_train_scaled, y_train)
        
        # 在测试集上评估
        y_pred = self.classifier.predict(X_test_scaled)
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        self.is_trained = True
        
        return accuracy, report
    
    def optimize_hyperparameters(self, X: np.ndarray, y: np.ndarray, 
                               param_grid: dict, cv: int = 5) -> dict:
        """
        优化超参数
        
        Args:
            X: 特征矩阵
            y: 标签向量
            param_grid: 参数网格
            cv: 交叉验证折数
            
        Returns:
            最佳参数
        """
        # 特征缩放
        X_scaled = self.scaler.fit_transform(X)
        
        # 创建基础分类器
        base_classifier = self._create_classifier()
        
        # 创建网格搜索
        grid_search = GridSearchCV(
            base_classifier, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
        
        # 执行网格搜索
        grid_search.fit(X_scaled, y)
        
        # 获取最佳参数
        best_params = grid_search.best_params_
        
        # 使用最佳参数创建分类器
        self.classifier = grid_search.best_estimator_
        self.is_trained = True
        
        return best_params
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测类别
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测的类别
        """
        if not self.is_trained:
            raise RuntimeError("分类器尚未训练")
        
        # 特征缩放
        X_scaled = self.scaler.transform(X)
        
        # 预测
        return self.classifier.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        预测概率
        
        Args:
            X: 特征矩阵
            
        Returns:
            预测的概率
        """
        if not self.is_trained:
            raise RuntimeError("分类器尚未训练")
        
        if not hasattr(self.classifier, "predict_proba"):
            raise AttributeError(f"{self.classifier_type}分类器不支持概率预测")
        
        # 特征缩放
        X_scaled = self.scaler.transform(X)
        
        # 预测概率
        return self.classifier.predict_proba(X_scaled)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, dict, np.ndarray]:
        """
        评估分类器
        
        Args:
            X: 特征矩阵
            y: 标签向量
            
        Returns:
            (准确率, 分类报告, 混淆矩阵)
        """
        if not self.is_trained:
            raise RuntimeError("分类器尚未训练")
        
        # 特征缩放
        X_scaled = self.scaler.transform(X)
        
        # 预测
        y_pred = self.classifier.predict(X_scaled)
        
        # 计算评估指标
        accuracy = accuracy_score(y, y_pred)
        report = classification_report(y, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y, y_pred)
        
        return accuracy, report, conf_matrix
    
    def save_model(self, model_path: str) -> None:
        """
        保存模型
        
        Args:
            model_path: 模型保存路径
        """
        if not self.is_trained:
            raise RuntimeError("分类器尚未训练")
        
        # 确保目录存在
        directory = os.path.dirname(model_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
        
        # 保存模型
        model_data = {
            'classifier_type': self.classifier_type,
            'classifier': self.classifier,
            'scaler': self.scaler,
            'is_trained': self.is_trained
        }
        
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)
    
    @classmethod
    def load_model(cls, model_path: str) -> 'DigitClassifier':
        """
        加载模型
        
        Args:
            model_path: 模型路径
            
        Returns:
            加载的分类器实例
        """
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        
        # 创建分类器实例
        classifier = cls(classifier_type=model_data['classifier_type'])
        classifier.classifier = model_data['classifier']
        classifier.scaler = model_data['scaler']
        classifier.is_trained = model_data['is_trained']
        
        return classifier
