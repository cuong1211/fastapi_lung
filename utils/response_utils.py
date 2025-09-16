from datetime import datetime
from typing import List, Dict, Any
import logging
from api.schemas import (
    PredictionResult,
    SegmentInfo,
    ProcessingInfo,
    PredictionResponse,
    FastPredictionResponse,
    HealthResponse,
    ErrorResponse,
)
from config import settings

logger = logging.getLogger(__name__)


def format_predictions(predictions: List[Dict]) -> List[PredictionResult]:
    """
    Format raw predictions to PredictionResult objects

    Args:
        predictions: Raw prediction list

    Returns:
        List of PredictionResult objects
    """
    try:
        formatted_predictions = []
        for pred in predictions:
            formatted_predictions.append(
                PredictionResult(
                    class_name=pred["class"], confidence=round(pred["confidence"], 4)
                )
            )
        return formatted_predictions

    except Exception as e:
        logger.error(f"❌ Error formatting predictions: {e}")
        return []


def format_segment_details(segment_details: List[Dict]) -> List[SegmentInfo]:
    """
    Format raw segment details to SegmentInfo objects

    Args:
        segment_details: Raw segment details list

    Returns:
        List of SegmentInfo objects
    """
    try:
        formatted_segments = []
        for segment in segment_details:
            formatted_predictions = format_predictions(segment["predictions"])
            formatted_segments.append(
                SegmentInfo(
                    segment_id=segment["segment_id"],
                    bbox=segment["bbox"],
                    predictions=formatted_predictions,
                )
            )
        return formatted_segments

    except Exception as e:
        logger.error(f"❌ Error formatting segment details: {e}")
        return []


def create_prediction_response(
    image_name: str,
    predictions: List[Dict],
    num_segments: int,
    segment_details: List[Dict],
    processing_info: Dict,
    masked_image_base64: str = None,
) -> PredictionResponse:
    """
    Create complete prediction response

    Args:
        image_name: Original filename
        predictions: Final predictions
        num_segments: Number of detected segments
        segment_details: Segment details
        processing_info: Processing information
        masked_image_base64: LIME explanation image (optional)

    Returns:
        PredictionResponse object
    """
    try:
        return PredictionResponse(
            image_name=image_name,
            predictions=format_predictions(predictions),
            num_segments_detected=num_segments,
            segment_details=format_segment_details(segment_details),
            processing_info=ProcessingInfo(**processing_info),
            masked_image_base64=masked_image_base64,
        )

    except Exception as e:
        logger.error(f"❌ Error creating prediction response: {e}")
        raise e


def create_fast_prediction_response(
    image_name: str,
    predictions: List[Dict],
    num_segments: int,
    segment_details: List[Dict],
    processing_info: Dict,
) -> FastPredictionResponse:
    """
    Create fast prediction response (without LIME)

    Args:
        image_name: Original filename
        predictions: Final predictions
        num_segments: Number of detected segments
        segment_details: Segment details
        processing_info: Processing information

    Returns:
        FastPredictionResponse object
    """
    try:
        return FastPredictionResponse(
            image_name=image_name,
            predictions=format_predictions(predictions),
            num_segments_detected=num_segments,
            segment_details=format_segment_details(segment_details),
            processing_info=ProcessingInfo(**processing_info),
        )

    except Exception as e:
        logger.error(f"❌ Error creating fast prediction response: {e}")
        raise e


def create_health_response(models_loaded: bool) -> HealthResponse:
    """
    Create health check response

    Args:
        models_loaded: Whether models are loaded successfully

    Returns:
        HealthResponse object
    """
    try:
        return HealthResponse(
            status="healthy" if models_loaded else "unhealthy",
            models_loaded=models_loaded,
            timestamp=datetime.now(),
            app_name=settings.app_name,
            version=settings.app_version,
        )

    except Exception as e:
        logger.error(f"❌ Error creating health response: {e}")
        raise e


def create_error_response(error_message: str, detail: str = None) -> ErrorResponse:
    """
    Create error response

    Args:
        error_message: Main error message
        detail: Detailed error information (optional)

    Returns:
        ErrorResponse object
    """
    try:
        return ErrorResponse(
            error=error_message, detail=detail, timestamp=datetime.now()
        )

    except Exception as e:
        logger.error(f"❌ Error creating error response: {e}")
        raise e


def validate_file_upload(file_content_type: str, file_size: int) -> tuple:
    """
    Validate uploaded file

    Args:
        file_content_type: MIME type of uploaded file
        file_size: Size of uploaded file in bytes

    Returns:
        (is_valid, error_message)
    """
    try:
        # Check file type
        if file_content_type not in settings.allowed_file_types:
            return (
                False,
                f"File type {file_content_type} not allowed. Allowed types: {settings.allowed_file_types}",
            )

        # Check file size
        if file_size > settings.max_file_size:
            max_size_mb = settings.max_file_size / (1024 * 1024)
            current_size_mb = file_size / (1024 * 1024)
            return (
                False,
                f"File size {current_size_mb:.1f}MB exceeds maximum allowed size {max_size_mb}MB",
            )

        return True, None

    except Exception as e:
        logger.error(f"❌ Error validating file upload: {e}")
        return False, "File validation error"


def log_prediction_summary(
    image_name: str,
    predictions: List[Dict],
    num_segments: int,
    processing_time: float = None,
) -> None:
    """
    Log prediction summary for monitoring

    Args:
        image_name: Image filename
        predictions: Final predictions
        num_segments: Number of segments
        processing_time: Total processing time in seconds
    """
    try:
        top_prediction = (
            predictions[0] if predictions else {"class": "None", "confidence": 0.0}
        )

        log_message = (
            f"🎯 Prediction Summary - "
            f"Image: {image_name}, "
            f"Segments: {num_segments}, "
            f"Top: {top_prediction['class']} ({top_prediction['confidence']:.3f})"
        )

        if processing_time:
            log_message += f", Time: {processing_time:.2f}s"

        logger.info(log_message)

    except Exception as e:
        logger.error(f"❌ Error logging prediction summary: {e}")


def calculate_confidence_stats(predictions: List[Dict]) -> Dict[str, Any]:
    """
    Calculate confidence statistics

    Args:
        predictions: List of predictions

    Returns:
        Dictionary with confidence statistics
    """
    try:
        if not predictions:
            return {
                "min_confidence": 0.0,
                "max_confidence": 0.0,
                "avg_confidence": 0.0,
                "total_classes": 0,
            }

        confidences = [pred["confidence"] for pred in predictions]

        return {
            "min_confidence": round(min(confidences), 4),
            "max_confidence": round(max(confidences), 4),
            "avg_confidence": round(sum(confidences) / len(confidences), 4),
            "total_classes": len(predictions),
        }

    except Exception as e:
        logger.error(f"❌ Error calculating confidence stats: {e}")
        return {}
