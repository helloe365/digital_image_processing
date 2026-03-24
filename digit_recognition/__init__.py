"""
手写数字识别模块
"""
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

from digit_recognition.classifier import (
    DigitClassifier
)

from digit_recognition.evaluation import (
    plot_confusion_matrix,
    plot_classification_report,
    plot_misclassified_examples,
    plot_learning_curve,
    plot_feature_importance
)

__all__ = [
    'preprocess_image',
    'extract_digits',
    'normalize_digit',
    'augment_data',
    'extract_hog_features',
    'extract_histogram_features',
    'extract_zoning_features',
    'extract_contour_features',
    'extract_moment_features',
    'combine_features',
    'DigitClassifier',
    'plot_confusion_matrix',
    'plot_classification_report',
    'plot_misclassified_examples',
    'plot_learning_curve',
    'plot_feature_importance'
]
