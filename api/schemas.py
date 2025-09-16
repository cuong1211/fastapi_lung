from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class PredictionResult(BaseModel):
    """Single prediction result"""
    class_name: str = Field(..., alias="class", description="Predicted class name")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    
    model_config = {
        "populate_by_name": True
    }

class SegmentInfo(BaseModel):
    """Information about a detected segment"""
    segment_id: int = Field(..., description="Unique segment identifier")
    bbox: List[int] = Field(..., description="Bounding box coordinates [x1, y1, x2, y2]")
    predictions: List[PredictionResult] = Field(..., description="Predictions for this segment")

class ProcessingInfo(BaseModel):
    """Information about the processing pipeline"""
    phase1_segments: int = Field(..., description="Number of segments detected in phase 1")
    phase2_total_classifications: int = Field(..., description="Total classifications from phase 2")
    final_classes: int = Field(..., description="Number of final unique classes")

class PredictionResponse(BaseModel):
    """Main prediction response"""
    image_name: str = Field(..., description="Original filename")
    predictions: List[PredictionResult] = Field(..., description="Final averaged predictions")
    num_segments_detected: int = Field(..., description="Total number of segments detected")
    segment_details: List[SegmentInfo] = Field(..., description="Details for each segment")
    processing_info: ProcessingInfo = Field(..., description="Processing pipeline information")
    masked_image_base64: Optional[str] = Field(None, description="LIME explanation image as base64")

class FastPredictionResponse(BaseModel):
    """Fast prediction response without LIME"""
    image_name: str = Field(..., description="Original filename")
    predictions: List[PredictionResult] = Field(..., description="Final averaged predictions")
    num_segments_detected: int = Field(..., description="Total number of segments detected")
    segment_details: List[SegmentInfo] = Field(..., description="Details for each segment")
    processing_info: ProcessingInfo = Field(..., description="Processing pipeline information")

class HealthResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    models_loaded: bool = Field(..., description="Whether models are loaded")
    timestamp: datetime = Field(..., description="Response timestamp")
    app_name: str = Field(..., description="Application name")
    version: str = Field(..., description="Application version")

class ErrorResponse(BaseModel):
    """Error response"""
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: datetime = Field(..., description="Error timestamp")

class DebugResponse(BaseModel):
    """Debug response for model inspection"""
    class_names: Dict[str, str] = Field(..., description="Class ID to name mapping")
    results_info: List[Dict[str, Any]] = Field(..., description="Raw model output information")
    
    model_config = {
        "protected_namespaces": ()
    }

class CompareResponse(BaseModel):
    """Compare predictions response"""
    full_image_prediction: Dict[str, float] = Field(..., description="Prediction on full image")
    segment_predictions: List[Dict[str, Any]] = Field(..., description="Predictions on individual segments")
    num_segments: int = Field(..., description="Number of segments detected")