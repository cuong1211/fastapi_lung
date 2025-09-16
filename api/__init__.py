# api/__init__.py
"""
API package for Lung Disease Detection API

This package contains the FastAPI routes, schemas, and API-related components:
- routes: All API endpoints and request handlers
- schemas: Pydantic models for request/response validation
"""

from .routes import router
from .schemas import (
    # Response schemas
    PredictionResponse,
    FastPredictionResponse,
    HealthResponse,
    ErrorResponse,
    DebugResponse,
    CompareResponse,
    
    # Data schemas
    PredictionResult,
    SegmentInfo,
    ProcessingInfo
)

__version__ = "1.0.0"
__all__ = [
    # Router
    "router",
    
    # Response schemas
    "PredictionResponse",
    "FastPredictionResponse", 
    "HealthResponse",
    "ErrorResponse",
    "DebugResponse",
    "CompareResponse",
    
    # Data schemas
    "PredictionResult",
    "SegmentInfo", 
    "ProcessingInfo"
]

# API endpoint information
ENDPOINTS = {
    "predict": {
        "path": "/predict",
        "method": "POST",
        "description": "Full prediction with optional LIME explanation",
        "response_model": "PredictionResponse"
    },
    "predict_fast": {
        "path": "/predict_fast", 
        "method": "POST",
        "description": "Fast prediction without LIME explanation",
        "response_model": "FastPredictionResponse"
    },
    "health": {
        "path": "/health",
        "method": "GET", 
        "description": "Health check endpoint",
        "response_model": "HealthResponse"
    },
    "debug": {
        "path": "/debug",
        "method": "POST",
        "description": "Debug endpoint for raw model outputs",
        "response_model": "DebugResponse"
    },
    "compare": {
        "path": "/compare",
        "method": "POST",
        "description": "Compare full image vs segment predictions", 
        "response_model": "CompareResponse"
    }
}
