# utils/__init__.py
"""
Utilities package for Lung Disease Detection API

This package contains utility functions for image processing, response formatting,
and other common operations:
- image_utils: Image processing, conversion, and manipulation functions
- response_utils: API response formatting and validation utilities
"""

# Image utilities
from .image_utils import (
    # Core image operations
    read_image_from_bytes,
    read_image_from_path,
    image_to_base64,
    base64_to_image,
    
    # Image transformations
    resize_image,
    crop_image,
    normalize_image,
    denormalize_image,
    pad_image,
    rotate_image,
    flip_image,
    
    # Image utilities
    validate_image,
    get_image_info,
    save_image
)

# Response utilities  
from .response_utils import (
    # Response formatters
    create_prediction_response,
    create_fast_prediction_response,
    create_health_response,
    create_error_response,
    
    # Data formatters
    format_predictions,
    format_segment_details,
    
    # Validation and helpers
    validate_file_upload,
    log_prediction_summary,
    calculate_confidence_stats
)

__version__ = "1.0.0"
__all__ = [
    # Image utilities
    "read_image_from_bytes",
    "read_image_from_path", 
    "image_to_base64",
    "base64_to_image",
    "resize_image",
    "crop_image", 
    "normalize_image",
    "denormalize_image",
    "pad_image",
    "rotate_image",
    "flip_image",
    "validate_image",
    "get_image_info",
    "save_image",
    
    # Response utilities
    "create_prediction_response",
    "create_fast_prediction_response",
    "create_health_response", 
    "create_error_response",
    "format_predictions",
    "format_segment_details",
    "validate_file_upload",
    "log_prediction_summary",
    "calculate_confidence_stats"
]

# Utility constants
IMAGE_FORMATS = {
    'JPEG': ['.jpg', '.jpeg'],
    'PNG': ['.png'],
    'WEBP': ['.webp'],
    'BMP': ['.bmp'],
    'TIFF': ['.tiff', '.tif']
}

SUPPORTED_DTYPES = [
    'uint8', 'uint16', 'uint32',
    'int8', 'int16', 'int32', 
    'float16', 'float32', 'float64'
]

DEFAULT_CONFIG = {
    "max_image_size": (2048, 2048),
    "default_quality": 95,
    "default_format": "PNG",
    "interpolation": "linear"
}