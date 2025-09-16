from fastapi import APIRouter, File, UploadFile, HTTPException, Query
from fastapi.responses import JSONResponse
import time
import logging
from typing import Optional

from models.yolo_predictor import TwoPhaseYOLOPredictor
from models.lime_explainer import LIMEExplainer
from utils.image_utils import read_image_from_bytes, image_to_base64
from utils.response_utils import (
    create_prediction_response, create_fast_prediction_response,
    create_health_response, create_error_response, validate_file_upload,
    log_prediction_summary
)
from api.schemas import (
    PredictionResponse, FastPredictionResponse, HealthResponse,
    DebugResponse, CompareResponse
)
# Import cv2 check
try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

from config import settings

logger = logging.getLogger(__name__)

# Initialize router
router = APIRouter()

# Global variables for models (will be initialized in main.py)
predictor: Optional[TwoPhaseYOLOPredictor] = None
lime_explainer: Optional[LIMEExplainer] = None

def set_models(pred: TwoPhaseYOLOPredictor, explainer: LIMEExplainer):
    """Set global model instances"""
    global predictor, lime_explainer
    predictor = pred
    lime_explainer = explainer

@router.get("/", tags=["General"])
async def root():
    """Root endpoint"""
    return {
        "message": f"{settings.app_name} v{settings.app_version}",
        "status": "running",
        "docs": "/docs"
    }

@router.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    models_loaded = predictor is not None
    return create_health_response(models_loaded)

@router.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(
    file: UploadFile = File(...),
    enable_lime: bool = Query(True, description="Enable LIME explanation")
):
    """
    Main prediction endpoint with optional LIME explanation
    
    - **file**: Image file to analyze
    - **enable_lime**: Whether to generate LIME explanation (default: True)
    """
    start_time = time.time()
    
    # Check if models are loaded
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Validate file
    file_content = await file.read()
    is_valid, error_msg = validate_file_upload(file.content_type, len(file_content))
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)
    
    try:
        # Read and process image
        image = read_image_from_bytes(file_content)
        
        # Two-phase prediction
        predictions, segment_details, processing_info = predictor.predict(image)
        
        if not predictions:
            return create_prediction_response(
                image_name=file.filename,
                predictions=[],
                num_segments=processing_info["phase1_segments"],
                segment_details=[],
                processing_info=processing_info,
                masked_image_base64=None
            )
        
        # Generate LIME explanation if requested
        masked_image_base64 = None
        if enable_lime and lime_explainer is not None:
            try:
                logger.info("🔬 Generating LIME explanation...")
                explanation, masked_image = lime_explainer.generate_explanation(image)
                masked_image_base64 = image_to_base64(masked_image)
            except Exception as e:
                logger.warning(f"⚠️ LIME failed: {e}, skipping...")
        
        # Log summary
        processing_time = time.time() - start_time
        log_prediction_summary(file.filename, predictions, processing_info["phase1_segments"], processing_time)
        
        return create_prediction_response(
            image_name=file.filename,
            predictions=predictions,
            num_segments=processing_info["phase1_segments"],
            segment_details=segment_details,
            processing_info=processing_info,
            masked_image_base64=masked_image_base64
        )
        
    except Exception as e:
        logger.error(f"❌ Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@router.post("/predict_fast", response_model=FastPredictionResponse, tags=["Prediction"])
async def predict_fast(file: UploadFile = File(...)):
    """
    Fast prediction endpoint without LIME explanation
    
    - **file**: Image file to analyze
    """
    start_time = time.time()
    
    # Check if models are loaded
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    # Validate file
    file_content = await file.read()
    is_valid, error_msg = validate_file_upload(file.content_type, len(file_content))
    if not is_valid:
        raise HTTPException(status_code=400, detail=error_msg)
    
    try:
        # Read and process image
        image = read_image_from_bytes(file_content)
        
        # Two-phase prediction
        predictions, segment_details, processing_info = predictor.predict(image)
        
        # Log summary
        processing_time = time.time() - start_time
        log_prediction_summary(file.filename, predictions, processing_info["phase1_segments"], processing_time)
        
        return create_fast_prediction_response(
            image_name=file.filename,
            predictions=predictions,
            num_segments=processing_info["phase1_segments"],
            segment_details=segment_details,
            processing_info=processing_info
        )
        
    except Exception as e:
        logger.error(f"❌ Fast prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Fast prediction error: {str(e)}")

@router.post("/debug", response_model=DebugResponse, tags=["Debug"])
async def debug_prediction(file: UploadFile = File(...)):
    """
    Debug endpoint to inspect raw model outputs
    
    - **file**: Image file to analyze
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        file_content = await file.read()
        image = read_image_from_bytes(file_content)
        
        # Test classification model directly
        results = predictor.cls_model(image)
        
        debug_info = {
            "class_names": predictor.cls_model.names,  # Changed from model_names
            "results_info": []
        }
        
        for i, result in enumerate(results):
            result_info = {
                "result_index": i,
                "has_boxes": result.boxes is not None,
                "has_probs": result.probs is not None,
            }
            
            if result.probs is not None:
                probs = result.probs.data.cpu().numpy()
                result_info["probs"] = probs.tolist()
                result_info["top_class"] = int(result.probs.top1)
                result_info["top_confidence"] = float(result.probs.top1conf)
            
            if result.boxes is not None:
                result_info["num_boxes"] = len(result.boxes)
                
            debug_info["results_info"].append(result_info)
        
        return DebugResponse(**debug_info)
        
    except Exception as e:
        logger.error(f"❌ Debug error: {e}")
        raise HTTPException(status_code=500, detail=f"Debug error: {str(e)}")

@router.post("/compare", response_model=CompareResponse, tags=["Debug"])
async def compare_predictions(file: UploadFile = File(...)):
    """
    Compare predictions between full image vs segments approach
    
    - **file**: Image file to analyze
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Models not loaded")
    
    try:
        file_content = await file.read()
        image = read_image_from_bytes(file_content)
        
        # 1. Prediction on full image
        full_prediction = predictor.predict_full_image(image)
        
        # 2. Two-phase prediction (segments)
        segments = predictor.segment_image(image)
        segment_predictions = []
        
        for i, segment in enumerate(segments):
            if segment['segment_image'].size > 0:
                # Need to import cv2 here for resize
                if not CV2_AVAILABLE:
                    raise HTTPException(status_code=500, detail="OpenCV required for image processing")
                import cv2
                segment_img = cv2.resize(segment['segment_image'], (640, 640))
                seg_prediction = predictor.predict_full_image(segment_img)
                
                segment_predictions.append({
                    "segment_id": i,
                    "bbox": segment['bbox'],
                    "predictions": seg_prediction
                })
        
        return CompareResponse(
            full_image_prediction=full_prediction,
            segment_predictions=segment_predictions,
            num_segments=len(segments)
        )
        
    except Exception as e:
        logger.error(f"❌ Compare error: {e}")
        raise HTTPException(status_code=500, detail=f"Compare error: {str(e)}")

# Note: Exception handlers should be added to the main app, not router
# These will be moved to main.py