# models/__init__.py
"""
Models package for Lung Disease Detection API

This package contains the core prediction models and explanation components:
- TwoPhaseYOLOPredictor: Main prediction pipeline combining segmentation and classification
- LIMEExplainer: LIME-based explanation generator for model predictions
"""

from .yolo_predictor import TwoPhaseYOLOPredictor
from .lime_explainer import LIMEExplainer

__version__ = "1.0.0"
__all__ = [
    "TwoPhaseYOLOPredictor", 
    "LIMEExplainer"
]

# Provide easy access to model information
SUPPORTED_MODELS = {
    "segmentation": {
        "description": "YOLO model for lung region segmentation",
        "input_size": (640, 640),
        "classes": ["lungs"]
    },
    "classification": {
        "description": "YOLO model for disease classification", 
        "input_size": (640, 640),
        "classes": [
            "Bacterial Pneumonia",
            "Corona Virus Disease", 
            "Normal",
            "Tuberculosis",
            "Viral Pneumonia"
        ]
    }
}
