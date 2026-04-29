"""
Configuration management for the Financial Close Agent
"""

import os
from functools import lru_cache
from typing import List
from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    """Application settings"""
    
    # Application settings
    APP_NAME: str = "Intelligent Financial Close Agent"
    DEBUG: bool = Field(default=False, env="DEBUG")
    HOST: str = Field(default="0.0.0.0", env="HOST")
    PORT: int = Field(default=8000, env="PORT")
    ALLOWED_HOSTS: List[str] = Field(default=["*"], env="ALLOWED_HOSTS")
    
    # Database settings
    DATABASE_URL: str = Field(
        default="postgresql://user:password@localhost/financial_close",
        env="DATABASE_URL"
    )
    
    # SAP connection settings
    SAP_ASHOST: str = Field(env="SAP_ASHOST")
    SAP_SYSNR: str = Field(env="SAP_SYSNR")
    SAP_CLIENT: str = Field(env="SAP_CLIENT")
    SAP_USER: str = Field(env="SAP_USER")
    SAP_PASSWORD: str = Field(env="SAP_PASSWORD")
    
    # ML Model settings
    MODEL_PATH: str = Field(default="models/", env="MODEL_PATH")
    ANOMALY_THRESHOLD: float = Field(default=0.95, env="ANOMALY_THRESHOLD")
    
    # Logging settings
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    LOG_FILE: str = Field(default="logs/app.log", env="LOG_FILE")
    
    class Config:
        env_file = ".env"
        case_sensitive = True


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()
