import cv2
import numpy as np
import base64
import io
from PIL import Image, ImageOps
from typing import Tuple, Union, Optional
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

def read_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Read image from bytes and convert to RGB numpy array
    
    Args:
        image_bytes: Raw image bytes
        
    Returns:
        RGB image as numpy array
        
    Raises:
        ValueError: If image cannot be decoded
    """
    try:
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        # Decode image
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Could not decode image - invalid image format")
            
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        logger.info(f"✅ Image loaded successfully: {image_rgb.shape}")
        return image_rgb
        
    except Exception as e:
        logger.error(f"❌ Error reading image from bytes: {e}")
        raise ValueError(f"Failed to read image: {str(e)}")

def read_image_from_path(image_path: Union[str, Path]) -> np.ndarray:
    """
    Read image from file path and convert to RGB
    
    Args:
        image_path: Path to image file
        
    Returns:
        RGB image as numpy array
    """
    try:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found: {image_path}")
            
        # Read with OpenCV
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError(f"Could not read image from: {image_path}")
            
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        logger.info(f"✅ Image loaded from {image_path}: {image_rgb.shape}")
        return image_rgb
        
    except Exception as e:
        logger.error(f"❌ Error reading image from path: {e}")
        raise

def image_to_base64(image: np.ndarray, format: str = 'PNG', quality: int = 95) -> str:
    """
    Convert numpy image array to base64 string
    
    Args:
        image: Image as numpy array (RGB or BGR)
        format: Output format ('PNG', 'JPEG', 'WEBP')
        quality: JPEG quality (1-100, only for JPEG)
        
    Returns:
        Base64 encoded string
        
    Raises:
        ValueError: If image conversion fails
    """
    try:
        # Validate input
        if not validate_image(image):
            raise ValueError("Invalid image array")
            
        # Ensure image is uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = np.clip(image, 0, 255).astype(np.uint8)
        
        # Convert to PIL Image
        if len(image.shape) == 3:
            pil_img = Image.fromarray(image)
        else:
            pil_img = Image.fromarray(image, mode='L')
        
        # Save to buffer
        buffer = io.BytesIO()
        
        # Set save parameters based on format
        save_kwargs = {}
        if format.upper() == 'JPEG':
            save_kwargs['quality'] = quality
            save_kwargs['optimize'] = True
        elif format.upper() == 'PNG':
            save_kwargs['optimize'] = True
        
        pil_img.save(buffer, format=format.upper(), **save_kwargs)
        
        # Encode to base64
        img_str = base64.b64encode(buffer.getvalue()).decode('utf-8')
        
        logger.debug(f"✅ Image converted to base64 ({format}, {len(img_str)} chars)")
        return img_str
        
    except Exception as e:
        logger.error(f"❌ Error converting image to base64: {e}")
        raise ValueError(f"Failed to convert image to base64: {str(e)}")

def base64_to_image(base64_string: str) -> np.ndarray:
    """
    Convert base64 string to numpy image array
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        RGB image as numpy array
    """
    try:
        # Remove data URL prefix if present
        if base64_string.startswith('data:image'):
            base64_string = base64_string.split(',')[1]
            
        # Decode base64
        image_bytes = base64.b64decode(base64_string)
        
        # Convert to numpy array
        return read_image_from_bytes(image_bytes)
        
    except Exception as e:
        logger.error(f"❌ Error converting base64 to image: {e}")
        raise ValueError(f"Failed to convert base64 to image: {str(e)}")

def resize_image(
    image: np.ndarray, 
    target_size: Tuple[int, int], 
    keep_aspect_ratio: bool = True,
    interpolation: int = cv2.INTER_LINEAR
) -> np.ndarray:
    """
    Resize image to target size
    
    Args:
        image: Input image
        target_size: (width, height) tuple
        keep_aspect_ratio: Whether to maintain aspect ratio with padding
        interpolation: OpenCV interpolation method
        
    Returns:
        Resized image
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        target_w, target_h = target_size
        h, w = image.shape[:2]
        
        if keep_aspect_ratio:
            # Calculate scaling factor to maintain aspect ratio
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            
            # Resize image
            resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
            
            # Create padded image with black background
            if len(image.shape) == 3:
                result = np.zeros((target_h, target_w, image.shape[2]), dtype=image.dtype)
            else:
                result = np.zeros((target_h, target_w), dtype=image.dtype)
            
            # Calculate padding offsets to center the image
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            
            # Place resized image in center
            if len(image.shape) == 3:
                result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            else:
                result[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            
            return result
        else:
            # Direct resize without maintaining aspect ratio
            return cv2.resize(image, target_size, interpolation=interpolation)
            
    except Exception as e:
        logger.error(f"❌ Error resizing image: {e}")
        raise ValueError(f"Failed to resize image: {str(e)}")

def validate_image(image: np.ndarray) -> bool:
    """
    Validate if image is valid numpy array
    
    Args:
        image: Image array to validate
        
    Returns:
        True if valid, False otherwise
    """
    try:
        # Check if image is not None
        if image is None:
            return False
            
        # Check if it's a numpy array
        if not isinstance(image, np.ndarray):
            return False
            
        # Check if image has valid shape
        if len(image.shape) not in [2, 3]:
            return False
            
        # Check if image has valid dimensions
        if image.shape[0] == 0 or image.shape[1] == 0:
            return False
            
        # Check if image has valid channels (for color images)
        if len(image.shape) == 3 and image.shape[2] not in [1, 3, 4]:
            return False
            
        # Check data type
        if image.dtype not in [np.uint8, np.float32, np.float64]:
            return False
            
        return True
        
    except Exception:
        return False

def crop_image(image: np.ndarray, bbox: Union[list, tuple, np.ndarray]) -> np.ndarray:
    """
    Crop image using bounding box
    
    Args:
        image: Input image
        bbox: Bounding box [x1, y1, x2, y2]
        
    Returns:
        Cropped image
        
    Raises:
        ValueError: If bbox is invalid
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        if len(bbox) != 4:
            raise ValueError("Bounding box must have 4 coordinates [x1, y1, x2, y2]")
            
        x1, y1, x2, y2 = map(int, bbox)
        
        # Ensure coordinates are within image bounds
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(x1, min(x2, w))
        y2 = max(y1, min(y2, h))
        
        # Validate crop area
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid crop area: ({x1}, {y1}, {x2}, {y2})")
        
        # Crop image
        cropped = image[y1:y2, x1:x2]
        
        if cropped.size == 0:
            raise ValueError("Cropped image is empty")
            
        logger.debug(f"✅ Image cropped from {image.shape} to {cropped.shape}")
        return cropped
        
    except Exception as e:
        logger.error(f"❌ Error cropping image: {e}")
        raise ValueError(f"Failed to crop image: {str(e)}")

def normalize_image(image: np.ndarray, norm_type: str = '0-1') -> np.ndarray:
    """
    Normalize image values
    
    Args:
        image: Input image
        norm_type: Normalization type ('0-1', 'mean-std', 'z-score')
        
    Returns:
        Normalized image as float32
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        image_float = image.astype(np.float32)
        
        if norm_type == '0-1':
            # Normalize to [0, 1] range
            if image.dtype == np.uint8:
                return image_float / 255.0
            else:
                return (image_float - image_float.min()) / (image_float.max() - image_float.min())
                
        elif norm_type == 'mean-std':
            # Zero mean, unit variance
            mean = np.mean(image_float)
            std = np.std(image_float)
            return (image_float - mean) / (std + 1e-8)
            
        elif norm_type == 'z-score':
            # Z-score normalization
            return (image_float - np.mean(image_float)) / (np.std(image_float) + 1e-8)
            
        else:
            raise ValueError(f"Unknown normalization type: {norm_type}")
            
    except Exception as e:
        logger.error(f"❌ Error normalizing image: {e}")
        raise ValueError(f"Failed to normalize image: {str(e)}")

def denormalize_image(image: np.ndarray, target_dtype: np.dtype = np.uint8) -> np.ndarray:
    """
    Denormalize image from [0, 1] range to target dtype
    
    Args:
        image: Normalized image (assumed to be in [0, 1])
        target_dtype: Target data type (np.uint8, np.uint16)
        
    Returns:
        Denormalized image
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        if target_dtype == np.uint8:
            if image.max() <= 1.0:
                return (np.clip(image * 255.0, 0, 255)).astype(np.uint8)
            else:
                return np.clip(image, 0, 255).astype(np.uint8)
                
        elif target_dtype == np.uint16:
            if image.max() <= 1.0:
                return (np.clip(image * 65535.0, 0, 65535)).astype(np.uint16)
            else:
                return np.clip(image, 0, 65535).astype(np.uint16)
                
        else:
            return image.astype(target_dtype)
            
    except Exception as e:
        logger.error(f"❌ Error denormalizing image: {e}")
        raise ValueError(f"Failed to denormalize image: {str(e)}")

def get_image_info(image: np.ndarray) -> dict:
    """
    Get comprehensive information about an image
    
    Args:
        image: Input image
        
    Returns:
        Dictionary with image information
    """
    try:
        if not validate_image(image):
            return {"error": "Invalid image"}
            
        info = {
            "shape": image.shape,
            "dtype": str(image.dtype),
            "min_value": float(np.min(image)),
            "max_value": float(np.max(image)),
            "mean_value": float(np.mean(image)),
            "std_value": float(np.std(image)),
            "size_bytes": image.nbytes,
            "size_mb": round(image.nbytes / (1024 * 1024), 2)
        }
        
        if len(image.shape) == 3:
            info.update({
                "channels": image.shape[2],
                "width": image.shape[1],
                "height": image.shape[0],
                "is_color": True
            })
        else:
            info.update({
                "channels": 1,
                "width": image.shape[1] if len(image.shape) > 1 else image.shape[0],
                "height": image.shape[0],
                "is_color": False
            })
            
        # Additional statistics
        info.update({
            "unique_values": len(np.unique(image)),
            "zero_pixels": int(np.sum(image == 0)),
            "max_pixels": int(np.sum(image == np.max(image))),
            "is_normalized": image.max() <= 1.0 and image.min() >= 0.0
        })
            
        return info
        
    except Exception as e:
        logger.error(f"❌ Error getting image info: {e}")
        return {"error": f"Failed to get image info: {str(e)}"}

def pad_image(
    image: np.ndarray, 
    padding: Union[int, Tuple[int, int], Tuple[int, int, int, int]],
    pad_value: Union[int, float, Tuple] = 0
) -> np.ndarray:
    """
    Add padding to image
    
    Args:
        image: Input image
        padding: Padding size(s) - int, (pad_h, pad_w), or (top, right, bottom, left)
        pad_value: Value to pad with
        
    Returns:
        Padded image
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        if isinstance(padding, int):
            # Same padding on all sides
            pad_width = ((padding, padding), (padding, padding))
        elif len(padding) == 2:
            # (pad_h, pad_w)
            pad_h, pad_w = padding
            pad_width = ((pad_h, pad_h), (pad_w, pad_w))
        elif len(padding) == 4:
            # (top, right, bottom, left)
            top, right, bottom, left = padding
            pad_width = ((top, bottom), (left, right))
        else:
            raise ValueError("Invalid padding format")
            
        # Add channel dimension for color images
        if len(image.shape) == 3:
            pad_width = pad_width + ((0, 0),)
            
        # Apply padding
        padded = np.pad(image, pad_width, mode='constant', constant_values=pad_value)
        
        logger.debug(f"✅ Image padded from {image.shape} to {padded.shape}")
        return padded
        
    except Exception as e:
        logger.error(f"❌ Error padding image: {e}")
        raise ValueError(f"Failed to pad image: {str(e)}")

def rotate_image(image: np.ndarray, angle: float, center: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Rotate image by specified angle
    
    Args:
        image: Input image
        angle: Rotation angle in degrees (positive = counterclockwise)
        center: Rotation center (default: image center)
        
    Returns:
        Rotated image
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        h, w = image.shape[:2]
        
        # Default center is image center
        if center is None:
            center = (w // 2, h // 2)
            
        # Get rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Apply rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (w, h))
        
        logger.debug(f"✅ Image rotated by {angle} degrees")
        return rotated
        
    except Exception as e:
        logger.error(f"❌ Error rotating image: {e}")
        raise ValueError(f"Failed to rotate image: {str(e)}")

def flip_image(image: np.ndarray, axis: str = 'horizontal') -> np.ndarray:
    """
    Flip image along specified axis
    
    Args:
        image: Input image
        axis: 'horizontal', 'vertical', or 'both'
        
    Returns:
        Flipped image
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        if axis == 'horizontal':
            flipped = cv2.flip(image, 1)
        elif axis == 'vertical':
            flipped = cv2.flip(image, 0)
        elif axis == 'both':
            flipped = cv2.flip(image, -1)
        else:
            raise ValueError("Axis must be 'horizontal', 'vertical', or 'both'")
            
        logger.debug(f"✅ Image flipped {axis}")
        return flipped
        
    except Exception as e:
        logger.error(f"❌ Error flipping image: {e}")
        raise ValueError(f"Failed to flip image: {str(e)}")

def save_image(image: np.ndarray, filepath: Union[str, Path], quality: int = 95) -> bool:
    """
    Save image to file
    
    Args:
        image: Image to save
        filepath: Output file path
        quality: JPEG quality (1-100)
        
    Returns:
        True if successful
    """
    try:
        if not validate_image(image):
            raise ValueError("Invalid input image")
            
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert RGB to BGR for OpenCV
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
            
        # Save with appropriate parameters
        if filepath.suffix.lower() in ['.jpg', '.jpeg']:
            success = cv2.imwrite(str(filepath), image_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
        else:
            success = cv2.imwrite(str(filepath), image_bgr)
            
        if success:
            logger.info(f"✅ Image saved to {filepath}")
            return True
        else:
            logger.error(f"❌ Failed to save image to {filepath}")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error saving image: {e}")
        return False