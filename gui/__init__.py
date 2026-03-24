"""
GUI模块
"""
from gui.main_window import MainWindow
from gui.basic_operations_tab import BasicOperationsTab
from gui.spatial_domain_tab import SpatialDomainTab
from gui.frequency_domain_tab import FrequencyDomainTab
from gui.morphological_tab import MorphologicalTab
from gui.digit_recognition_tab import DigitRecognitionTab

__all__ = [
    'MainWindow',
    'BasicOperationsTab',
    'SpatialDomainTab',
    'FrequencyDomainTab',
    'MorphologicalTab',
    'DigitRecognitionTab'
]
