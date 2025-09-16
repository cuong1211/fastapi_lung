import cv2
import numpy as np
from typing import Dict, List
from ultralytics import YOLO
import logging
from config import settings

logger = logging.getLogger(__name__)

class TwoPhaseYOLOPredictor:
    """Two-phase YOLO predictor: Segmentation + Classification"""
    
    def __init__(self, segmentation_model_path: str, classification_model_path: str):
        """
        Initialize predictor with 2 YOLO models
        
        Args:
            segmentation_model_path: Path to segmentation model
            classification_model_path: Path to classification model
        """
        try:
            logger.info("Loading YOLO models...")
            self.seg_model = YOLO(segmentation_model_path)
            self.cls_model = YOLO(classification_model_path)
            logger.info("✅ Models loaded successfully!")
            
        except Exception as e:
            logger.error(f"❌ Error loading models: {e}")
            raise e
    
    def segment_image(self, image: np.ndarray, conf_threshold: float = None) -> List[Dict]:
        """
        Phase 1: Segmentation with YOLO
        
        Args:
            image: Input image array
            conf_threshold: Confidence threshold for detection
            
        Returns:
            List of detected segments
        """
        if conf_threshold is None:
            conf_threshold = settings.segmentation_conf_threshold
            
        logger.info(f"🔍 Phase 1: Segmentation (threshold={conf_threshold})")
        results = self.seg_model(image, conf=conf_threshold)
        segments = []
        
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for i, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = int(box.cls[0].cpu().numpy())
                    
                    # Crop segment from original image
                    segment = image[int(y1):int(y2), int(x1):int(x2)]
                    
                    segments.append({
                        'id': i,
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': float(conf),
                        'class': cls,
                        'segment_image': segment
                    })
                    
        logger.info(f"✅ Found {len(segments)} segments")
        return segments
    
    def classify_segments(self, segments: List[Dict], conf_threshold: float = None) -> List[Dict]:
        """
        Phase 2: Classification for each segment
        
        Args:
            segments: List of segments from phase 1
            conf_threshold: Confidence threshold for classification
            
        Returns:
            List of classification results
        """
        if conf_threshold is None:
            conf_threshold = settings.classification_conf_threshold
            
        logger.info(f"🎯 Phase 2: Classification (threshold={conf_threshold})")
        classifications = []
        
        for segment in segments:
            if segment['segment_image'].size > 0:
                # Resize segment if needed
                segment_img = cv2.resize(segment['segment_image'], (640, 640))
                
                # Predict with classification model
                results = self.cls_model(segment_img, conf=conf_threshold)
                
                segment_classifications = []
                for result in results:
                    
                    # Use result.probs for YOLO classification model
                    if result.probs is not None:
                        # Get probabilities and class names
                        probs = result.probs.data.cpu().numpy()
                        class_names = self.cls_model.names
                        
                        # Get all classes with confidence > threshold
                        for class_id, prob in enumerate(probs):
                            if prob >= conf_threshold:
                                class_name = class_names[class_id]
                                segment_classifications.append({
                                    'class': class_name,
                                    'confidence': float(prob)
                                })
                        
                        # If nothing above threshold, take top prediction
                        if not segment_classifications:
                            top_class_id = int(result.probs.top1)
                            top_conf = float(result.probs.top1conf)
                            top_class_name = class_names[top_class_id]
                            
                            segment_classifications.append({
                                'class': top_class_name,
                                'confidence': top_conf
                            })
                
                classifications.append({
                    'segment_id': segment['id'],
                    'bbox': segment['bbox'],
                    'classifications': segment_classifications
                })
                
        logger.info(f"✅ Classification completed for {len(classifications)} segments")
        return classifications
    
    def aggregate_predictions(self, classifications: List[Dict]) -> tuple:
        """
        Aggregate predictions from all segments
        
        Args:
            classifications: Classification results from phase 2
            
        Returns:
            (final_predictions, segment_details)
        """
        all_predictions = []
        segment_details = []
        
        for cls_result in classifications:
            for pred in cls_result['classifications']:
                all_predictions.append({
                    "class": pred['class'],
                    "confidence": pred['confidence'],
                    "segment_id": cls_result['segment_id']
                })
            
            # Store segment details
            segment_details.append({
                "segment_id": cls_result['segment_id'],
                "bbox": cls_result['bbox'],
                "predictions": [
                    {"class": pred['class'], "confidence": round(pred['confidence'], 4)}
                    for pred in cls_result['classifications']
                ]
            })
        
        # Calculate average confidence for each class across all segments
        class_totals = {}
        class_counts = {}
        
        for pred in all_predictions:
            class_name = pred['class']
            if class_name not in class_totals:
                class_totals[class_name] = 0
                class_counts[class_name] = 0
            class_totals[class_name] += pred['confidence']
            class_counts[class_name] += 1
        
        # Create final predictions with average confidence
        final_predictions = []
        for class_name in class_totals:
            avg_confidence = class_totals[class_name] / class_counts[class_name]
            final_predictions.append({
                "class": class_name,
                "confidence": round(avg_confidence, 4)
            })
        
        # Sort by confidence (highest first)
        final_predictions.sort(key=lambda x: x['confidence'], reverse=True)
        
        return final_predictions, segment_details
    
    def predict(self, image: np.ndarray, seg_threshold: float = None, cls_threshold: float = None) -> tuple:
        """
        Complete two-phase prediction pipeline
        
        Args:
            image: Input image array
            seg_threshold: Segmentation confidence threshold
            cls_threshold: Classification confidence threshold
            
        Returns:
            (final_predictions, segment_details, processing_info)
        """
        # Phase 1: Segmentation
        segments = self.segment_image(image, seg_threshold)
        
        if not segments:
            return [], [], {
                "phase1_segments": 0,
                "phase2_total_classifications": 0,
                "final_classes": 0
            }
        
        # Phase 2: Classification
        classifications = self.classify_segments(segments, cls_threshold)
        
        # Aggregate results
        final_predictions, segment_details = self.aggregate_predictions(classifications)
        
        # Processing info
        total_classifications = sum(len(cls['classifications']) for cls in classifications)
        processing_info = {
            "phase1_segments": len(segments),
            "phase2_total_classifications": total_classifications,
            "final_classes": len(final_predictions)
        }
        
        return final_predictions, segment_details, processing_info
    
    def predict_full_image(self, image: np.ndarray) -> Dict:
        """
        Predict on full image (for comparison/debug)
        
        Args:
            image: Input image array
            
        Returns:
            Dictionary of class predictions
        """
        results = self.cls_model(image)
        predictions = {}
        
        if results and results[0].probs is not None:
            probs = results[0].probs.data.cpu().numpy()
            for class_id, prob in enumerate(probs):
                class_name = self.cls_model.names[class_id]
                predictions[class_name] = round(float(prob), 4)
        
        return predictions