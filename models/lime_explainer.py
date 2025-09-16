import cv2
import numpy as np
from lime import lime_image
from skimage.segmentation import mark_boundaries
import logging
from config import settings
from models.yolo_predictor import TwoPhaseYOLOPredictor

logger = logging.getLogger(__name__)

class LIMEExplainer:
    """LIME explainer for two-phase YOLO predictions"""
    
    def __init__(self, predictor: TwoPhaseYOLOPredictor):
        """
        Initialize LIME explainer
        
        Args:
            predictor: TwoPhaseYOLOPredictor instance
        """
        self.predictor = predictor
        self.explainer = lime_image.LimeImageExplainer()
        
    def predict_function_wrapper(self, images: np.ndarray) -> np.ndarray:
        """
        Wrapper function for LIME - combines both prediction phases
        
        Args:
            images: Array of images to predict
            
        Returns:
            Array of prediction probabilities
        """
        predictions = []
        
        for img in images:
            # Convert from [0,1] to [0,255] if needed
            if img.max() <= 1.0:
                img = (img * 255).astype(np.uint8)
                
            try:
                # Phase 1: Segmentation
                segments = self.predictor.segment_image(img, conf_threshold=0.3)
                
                if not segments:
                    # If no segments detected, predict on full image
                    full_prediction = self.predictor.predict_full_image(img)
                    # Convert dict to probability array
                    probs = []
                    for class_id in sorted(self.predictor.cls_model.names.keys()):
                        class_name = self.predictor.cls_model.names[class_id]
                        probs.append(full_prediction.get(class_name, 0.0))
                    predictions.append(probs)
                    continue
                    
                # Phase 2: Classification
                classifications = self.predictor.classify_segments(segments, conf_threshold=0.1)
                
                # Aggregate results across segments
                class_probs = [0.0] * len(self.predictor.cls_model.names)
                total_weight = 0
                
                for cls_result in classifications:
                    for cls_pred in cls_result['classifications']:
                        # Find class index from class name
                        for class_id, class_name in self.predictor.cls_model.names.items():
                            if class_name == cls_pred['class']:
                                weight = cls_pred['confidence']
                                class_probs[class_id] += weight
                                total_weight += weight
                                break
                
                # Normalize probabilities
                if total_weight > 0:
                    class_probs = [p / total_weight for p in class_probs]
                else:
                    # Fallback: predict on full image
                    full_prediction = self.predictor.predict_full_image(img)
                    class_probs = []
                    for class_id in sorted(self.predictor.cls_model.names.keys()):
                        class_name = self.predictor.cls_model.names[class_id]
                        class_probs.append(full_prediction.get(class_name, 0.0))
                    
                predictions.append(class_probs)
                
            except Exception as e:
                logger.warning(f"Error in LIME prediction wrapper: {e}")
                # Return uniform probabilities as fallback
                uniform_prob = 1.0 / len(self.predictor.cls_model.names)
                predictions.append([uniform_prob] * len(self.predictor.cls_model.names))
                
        return np.array(predictions)
    
    def generate_explanation(self, image: np.ndarray, num_features: int = None) -> tuple:
        """
        Generate LIME explanation for image
        
        Args:
            image: Input image array
            num_features: Number of features to show in explanation
            
        Returns:
            (explanation, masked_image)
        """
        if num_features is None:
            num_features = settings.lime_num_features
            
        try:
            # Resize image for faster LIME processing
            h, w = image.shape[:2]
            max_size = settings.lime_max_image_size
            
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                small_image = cv2.resize(image, (new_w, new_h))
                logger.info(f"🔬 Resized image to {small_image.shape} for LIME processing")
            else:
                small_image = image.copy()
            
            logger.info(f"🔬 Generating LIME explanation with {settings.lime_num_samples} samples...")
            
            # Generate explanation
            explanation = self.explainer.explain_instance(
                small_image, 
                self.predict_function_wrapper,
                top_labels=2,  # Top 2 classes
                hide_color=0,
                num_samples=settings.lime_num_samples,
                num_features=num_features,
                batch_size=settings.lime_batch_size
            )
            
            # Create masked image
            temp, mask = explanation.get_image_and_mask(
                explanation.top_labels[0], 
                positive_only=True, 
                num_features=num_features,
                hide_rest=False
            )
            
            # Resize back to original size if needed
            if small_image.shape != image.shape:
                temp = cv2.resize(temp, (image.shape[1], image.shape[0]))
                mask = cv2.resize(
                    mask.astype(np.uint8), 
                    (image.shape[1], image.shape[0]), 
                    interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            
            # Create image with boundaries
            masked_image = mark_boundaries(temp / 255.0, mask)
            masked_image = (masked_image * 255).astype(np.uint8)
            
            logger.info("✅ LIME explanation completed!")
            return explanation, masked_image
            
        except Exception as e:
            logger.error(f"❌ LIME explanation failed: {e}")
            raise e
    
    def get_explanation_data(self, explanation, image_shape: tuple) -> dict:
        """
        Extract structured data from LIME explanation
        
        Args:
            explanation: LIME explanation object
            image_shape: Original image shape
            
        Returns:
            Dictionary with explanation data
        """
        try:
            explanation_data = {
                "top_labels": explanation.top_labels,
                "class_names": {},
                "feature_importance": {}
            }
            
            # Get class names for top labels
            for label in explanation.top_labels:
                if label < len(self.predictor.cls_model.names):
                    class_name = list(self.predictor.cls_model.names.values())[label]
                    explanation_data["class_names"][label] = class_name
            
            # Get feature importance for each top label
            for label in explanation.top_labels:
                importance = explanation.local_exp[label]
                explanation_data["feature_importance"][label] = importance
            
            return explanation_data
            
        except Exception as e:
            logger.warning(f"Could not extract explanation data: {e}")
            return {}