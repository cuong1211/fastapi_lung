import uvicorn
import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from config import settings, create_directories
from models.yolo_predictor import TwoPhaseYOLOPredictor
from models.lime_explainer import LIMEExplainer
from api.routes import router, set_models
from api.schemas import ErrorResponse
from utils.response_utils import create_error_response

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global model instances
predictor = None
lime_explainer = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan - startup and shutdown events"""
    
    # Startup
    logger.info("🚀 Starting Lung Disease Detection API...")
    
    # Create necessary directories
    create_directories()
    
    # Initialize models
    global predictor, lime_explainer
    
    try:
        # Check if model files exist
        seg_model_path = Path(settings.segmentation_model_path)
        cls_model_path = Path(settings.classification_model_path)
        
        if not seg_model_path.exists():
            logger.warning(f"⚠️ Segmentation model not found at {seg_model_path}")
            logger.info("Please place your segmentation model at the specified path")
            
        if not cls_model_path.exists():
            logger.warning(f"⚠️ Classification model not found at {cls_model_path}")
            logger.info("Please place your classification model at the specified path")
        
        if seg_model_path.exists() and cls_model_path.exists():
            # Initialize predictor
            logger.info("Loading YOLO models...")
            predictor = TwoPhaseYOLOPredictor(
                segmentation_model_path=str(seg_model_path),
                classification_model_path=str(cls_model_path)
            )
            
            # Initialize LIME explainer
            logger.info("Initializing LIME explainer...")
            lime_explainer = LIMEExplainer(predictor)
            
            # Set models in routes
            set_models(predictor, lime_explainer)
            
            logger.info("✅ All models loaded successfully!")
        else:
            logger.warning("⚠️ Models not loaded - API will run in limited mode")
            
    except Exception as e:
        logger.error(f"❌ Error during startup: {e}")
        logger.warning("⚠️ API will run without models loaded")
    
    logger.info(f"🎯 API ready at http://{settings.host}:{settings.port}")
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down API...")
    # Cleanup code here if needed
    logger.info("✅ Shutdown complete")

# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
    ## Lung Disease Detection API
    
    A two-phase deep learning system for lung disease detection:
    
    ### 🔍 Phase 1: Segmentation
    - Uses YOLO model to detect and segment lung regions
    - Isolates regions of interest from medical images
    
    ### 🎯 Phase 2: Classification  
    - Applies YOLO classification model to segmented regions
    - Predicts disease types with confidence scores
    
    ### 🔬 LIME Explanations
    - Provides visual explanations for predictions
    - Highlights important image regions
    
    ### 📊 Disease Classes
    - Normal
    - Corona Virus Disease
    - Bacterial Pneumonia  
    - Viral Pneumonia
    - Tuberculosis
    
    ### 🚀 Endpoints
    - `/predict`: Full prediction with LIME
    - `/predict_fast`: Fast prediction without LIME
    - `/debug`: Raw model output inspection
    - `/compare`: Compare full image vs segment predictions
    """,
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allow_origins,
    allow_credentials=settings.allow_credentials,
    allow_methods=settings.allow_methods,
    allow_headers=settings.allow_headers,
)

# Include routers
app.include_router(router)

# Add exception handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"❌ Unhandled error: {exc}")
    return JSONResponse(
        status_code=500,
        content=create_error_response("Internal server error", str(exc)).model_dump()
    )

# Custom startup message
@app.get("/info")
async def get_info():
    """Get API information"""
    return {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "models_loaded": predictor is not None,
        "lime_enabled": lime_explainer is not None,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "predict_fast": "/predict_fast", 
            "debug": "/debug",
            "compare": "/compare",
            "docs": "/docs"
        },
        "supported_formats": settings.allowed_file_types,
        "max_file_size_mb": settings.max_file_size / (1024 * 1024)
    }

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level="info"
    )