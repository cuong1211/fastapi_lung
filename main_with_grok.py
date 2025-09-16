import uvicorn
import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import threading
import time

# Ngrok integration
try:
    from pyngrok import ngrok, conf
    NGROK_AVAILABLE = True
except ImportError:
    print("⚠️ pyngrok not installed. Install with: pip install pyngrok")
    NGROK_AVAILABLE = False

from config import settings, create_directories
from models.yolo_predictor import TwoPhaseYOLOPredictor
from models.lime_explainer import LIMEExplainer
from api.routes import router, set_models
from utils.response_utils import create_error_response

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables
predictor = None
lime_explainer = None
ngrok_tunnel = None

def setup_ngrok(port: int = 8000, auth_token: str = None):
    """Setup ngrok tunnel"""
    global ngrok_tunnel
    
    if not NGROK_AVAILABLE:
        logger.warning("⚠️ Ngrok not available - API will only be accessible locally")
        return None
        
    try:
        # Set auth token if provided
        if auth_token:
            ngrok.set_auth_token(auth_token)
            
        # Kill existing tunnels
        ngrok.kill()
        
        # Create HTTP tunnel
        ngrok_tunnel = ngrok.connect(port, "http")
        public_url = ngrok_tunnel.public_url
        
        logger.info(f"🌐 Ngrok tunnel created!")
        logger.info(f"🔗 Public URL: {public_url}")
        logger.info(f"📊 Ngrok dashboard: http://localhost:4040")
        
        return public_url
        
    except Exception as e:
        logger.error(f"❌ Failed to setup ngrok: {e}")
        logger.info("💡 Make sure you have set your ngrok auth token:")
        logger.info("   ngrok config add-authtoken YOUR_TOKEN")
        return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan"""
    
    # Startup
    logger.info("🚀 Starting Lung Disease Detection API...")
    
    create_directories()
    
    # Initialize models
    global predictor, lime_explainer
    
    try:
        seg_model_path = Path(settings.segmentation_model_path)
        cls_model_path = Path(settings.classification_model_path)
        
        if seg_model_path.exists() and cls_model_path.exists():
            logger.info("Loading YOLO models...")
            predictor = TwoPhaseYOLOPredictor(
                segmentation_model_path=str(seg_model_path),
                classification_model_path=str(cls_model_path)
            )
            
            logger.info("Initializing LIME explainer...")
            lime_explainer = LIMEExplainer(predictor)
            
            set_models(predictor, lime_explainer)
            logger.info("✅ All models loaded successfully!")
        else:
            logger.warning("⚠️ Models not found - API will run in limited mode")
            
    except Exception as e:
        logger.error(f"❌ Error during model loading: {e}")
        logger.warning("⚠️ API will run without models loaded")
    
    # Setup ngrok tunnel
    if NGROK_AVAILABLE:
        # You can set your auth token here or via environment variable
        auth_token = '1sWBgfHbVA84tv19BOyIkzW0Bkv_2oG2mUE2fqxvwJJkJBmsb'  # Replace with your actual token if needed
        public_url = setup_ngrok(settings.port, auth_token)
        
        if public_url:
            # Store public URL for access
            app.state.public_url = public_url
    
    logger.info(f"🎯 Local API: http://{settings.host}:{settings.port}")
    if hasattr(app.state, 'public_url'):
        logger.info(f"🌍 Public API: {app.state.public_url}")
    
    yield
    
    # Shutdown
    logger.info("🔄 Shutting down API...")
    
    # Close ngrok tunnel
    if ngrok_tunnel:
        try:
            ngrok.kill()
            logger.info("✅ Ngrok tunnel closed")
        except Exception as e:
            logger.error(f"❌ Error closing ngrok: {e}")
    
    logger.info("✅ Shutdown complete")

# Create FastAPI app
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
    ## 🫁 Lung Disease Detection API
    
    A two-phase deep learning system for lung disease detection with public access via ngrok.
    
    ### 🔗 Access Methods
    - **Local**: http://localhost:8000
    - **Public**: Check startup logs for ngrok URL
    
    ### 🎯 Key Features
    - Two-phase YOLO detection (Segmentation → Classification)
    - LIME explanations for predictions  
    - Support for multiple disease types
    - Real-time processing
    
    ### 📊 Disease Classes
    - Normal
    - Corona Virus Disease
    - Bacterial Pneumonia
    - Viral Pneumonia  
    - Tuberculosis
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

# Exception handlers
@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    logger.error(f"❌ Unhandled error: {exc}")
    from fastapi.responses import JSONResponse
    return JSONResponse(
        status_code=500,
        content=create_error_response("Internal server error", str(exc)).model_dump()
    )

@app.get("/info")
async def get_info():
    """Get API information including public URL"""
    info = {
        "app_name": settings.app_name,
        "version": settings.app_version,
        "models_loaded": predictor is not None,
        "lime_enabled": lime_explainer is not None,
        "local_url": f"http://{settings.host}:{settings.port}",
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
    
    # Add public URL if available
    if hasattr(app.state, 'public_url'):
        info["public_url"] = app.state.public_url
        info["ngrok_dashboard"] = "http://localhost:4040"
        
    return info

if __name__ == "__main__":
    # Run the application
    print("🚀 Starting FastAPI with Ngrok integration...")
    print("📝 Note: Set your ngrok auth token first if you haven't:")
    print("   ngrok config add-authtoken YOUR_TOKEN")
    print("")
    
    uvicorn.run(
        "main_with_ngrok:app",
        host=settings.host,
        port=settings.port,
        reload=False,  # Disable reload for ngrok stability
        log_level="info"
    )