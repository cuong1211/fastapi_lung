import os
from pathlib import Path
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings"""

    # API Settings
    app_name: str = "Lung Disease Detection API"
    app_version: str = "1.0.0"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000

    # Model Paths
    segmentation_model_path: str = "weights/segmentation_model.pt"
    classification_model_path: str = "weights/classification_model.pt"

    # Model Settings
    segmentation_conf_threshold: float = 0.5
    classification_conf_threshold: float = 0.1

    # LIME Settings
    lime_num_samples: int = 200
    lime_num_features: int = 50
    lime_batch_size: int = 10
    lime_max_image_size: int = 300

    # CORS Settings
    allow_origins: list = ["*"]
    allow_credentials: bool = True
    allow_methods: list = ["*"]
    allow_headers: list = ["*"]

    # File Upload Settings
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    allowed_file_types: list = ["image/jpeg", "image/png", "image/jpg"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()


# Create necessary directories
def create_directories():
    """Create necessary directories if they don't exist"""
    dirs = ["weights", "temp", "logs"]

    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)


if __name__ == "__main__":
    create_directories()
    print("✅ Directories created successfully!")
