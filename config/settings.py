"""
Configuration settings for the Emotion-Aware NLP Dashboard
"""
import os
from pathlib import Path
from typing import Dict, Any

# Base paths
BASE_DIR = Path(__file__).parent.parent
APP_DIR = BASE_DIR / "app"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(exist_ok=True)

# Twitter API Configuration
TWITTER_API_CONFIG = {
    "bearer_token": os.getenv("TWITTER_BEARER_TOKEN"),
    "api_key": os.getenv("TWITTER_API_KEY"),
    "api_secret": os.getenv("TWITTER_API_SECRET"),
    "access_token": os.getenv("TWITTER_ACCESS_TOKEN"),
    "access_token_secret": os.getenv("TWITTER_ACCESS_TOKEN_SECRET"),
    "max_results": 100,  # Max tweets per request
    "rate_limit_wait": 15,  # Seconds to wait when rate limited
}

# Model Configuration
MODEL_CONFIG = {
    "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment",
    "emotion_model": "j-hartmann/emotion-english-distilroberta-base",
    "max_length": 512,
    "batch_size": 32,
    "inference_timeout": 0.4,  # 400ms max inference time
    "cache_size": 1000,  # Number of predictions to cache
}

# Dashboard Configuration
DASHBOARD_CONFIG = {
    "title": "Real-Time Social Media Emotion & Sentiment Dashboard",
    "description": "Analysing emotions and sentiment in social media posts",
    "max_tweets_display": 1000,
    "refresh_interval": 30,  # seconds
    "supported_languages": ["en"],  # English only for MVP
    "default_date_range_days": 7,
}

# Geographic Configuration
GEO_CONFIG = {
    "supported_regions": {
        "worldwide": {"name": "Worldwide", "bbox": None},
        "uk": {"name": "United Kingdom", "bbox": [-8.2, 49.8, 1.8, 60.9]},
        "us": {"name": "United States", "bbox": [-179.1, 18.9, -66.9, 71.4]},
        "europe": {"name": "Europe", "bbox": [-25.0, 35.0, 45.0, 71.0]},
        "asia": {"name": "Asia", "bbox": [60.0, -10.0, 180.0, 75.0]},
    },
    "default_region": "worldwide",
}

# Database Configuration
DATABASE_CONFIG = {
    "sqlite_path": DATA_DIR / "dashboard.db",
    "feedback_table": "user_feedback",
    "metrics_table": "model_metrics",
    "max_connections": 10,
}

# Explainability Configuration
EXPLAINABILITY_CONFIG = {
    "lime_samples": 1000,
    "lime_features": 10,
    "shap_samples": 100,
    "explanation_cache_size": 500,
}

# Ethics and Privacy Configuration
ETHICS_CONFIG = {
    "data_retention_days": int(os.getenv('DATA_RETENTION_DAYS', '30')),
    "anonymise_data": os.getenv('ANONYMIZE_DATA', 'true').lower() == 'true',
    "consent_required": os.getenv('CONSENT_REQUIRED', 'true').lower() == 'true',
    "privacy_policy_url": os.getenv('PRIVACY_POLICY_URL', '/about#privacy'),
    "contact_email": os.getenv('CONTACT_EMAIL', 'privacy@example.com'),
    "gdpr_compliance": os.getenv('GDPR_COMPLIANCE', 'true').lower() == 'true',
    "pii_detection": os.getenv('PII_DETECTION', 'true').lower() == 'true',
    "data_anonymization": os.getenv('DATA_ANONYMIZATION', 'true').lower() == 'true',
    "consent_tracking": os.getenv('CONSENT_TRACKING', 'true').lower() == 'true',
    "retention_policy": os.getenv('RETENTION_POLICY', 'true').lower() == 'true',
    "privacy_logging": os.getenv('PRIVACY_LOGGING', 'true').lower() == 'true',
    "data_export": os.getenv('DATA_EXPORT', 'true').lower() == 'true',
    "data_deletion": os.getenv('DATA_DELETION', 'true').lower() == 'true',
    "breach_detection": os.getenv('BREACH_DETECTION', 'true').lower() == 'true',
    "compliance_monitoring": os.getenv('COMPLIANCE_MONITORING', 'true').lower() == 'true',
    "dpo_email": os.getenv('DPO_EMAIL', 'privacy@example.com'),
    "supervisory_authority": os.getenv('SUPERVISORY_AUTHORITY', 'Local DPA'),
    "breach_notification_hours": int(os.getenv('BREACH_NOTIFICATION_HOURS', '72')),
    "privacy_impact_assessment": os.getenv('PRIVACY_IMPACT_ASSESSMENT', 'true').lower() == 'true',
    "data_minimization": os.getenv('DATA_MINIMIZATION', 'true').lower() == 'true',
    "purpose_limitation": os.getenv('PURPOSE_LIMITATION', 'true').lower() == 'true',
    "storage_limitation": os.getenv('STORAGE_LIMITATION', 'true').lower() == 'true',
    "accuracy_requirement": os.getenv('ACCURACY_REQUIREMENT', 'true').lower() == 'true',
    "security_measures": os.getenv('SECURITY_MEASURES', 'true').lower() == 'true',
    "transparency_requirement": os.getenv('TRANSPARENCY_REQUIREMENT', 'true').lower() == 'true',
    "consent_management": os.getenv('CONSENT_MANAGEMENT', 'true').lower() == 'true',
    "rights_management": os.getenv('RIGHTS_MANAGEMENT', 'true').lower() == 'true',
    "breach_procedures": os.getenv('BREACH_PROCEDURES', 'true').lower() == 'true',
    "dpo_appointment": os.getenv('DPO_APPOINTMENT', 'false').lower() == 'true',
    "privacy_by_design": os.getenv('PRIVACY_BY_DESIGN', 'true').lower() == 'true',
    "privacy_by_default": os.getenv('PRIVACY_BY_DEFAULT', 'true').lower() == 'true'
}

# Logging Configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": LOGS_DIR / "dashboard.log",
    "max_size": "10MB",
    "backup_count": 5,
}

# Evaluation Configuration
EVALUATION_CONFIG = {
    "test_size": 0.2,
    "bootstrap_samples": 1000,
    "confidence_level": 0.95,
    "metrics": ["accuracy", "precision", "recall", "f1_score"],
}

# Performance Configuration
PERFORMANCE_CONFIG = {
    "max_concurrent_requests": 10,
    "request_timeout": 30,
    "cache_ttl": 3600,  # 1 hour
    "enable_gpu": False,  # Set to True if GPU available
}

def get_config() -> Dict[str, Any]:
    """Get complete configuration dictionary"""
    return {
        "twitter_api": TWITTER_API_CONFIG,
        "model": MODEL_CONFIG,
        "dashboard": DASHBOARD_CONFIG,
        "geo": GEO_CONFIG,
        "database": DATABASE_CONFIG,
        "explainability": EXPLAINABILITY_CONFIG,
        "ethics": ETHICS_CONFIG,
        "logging": LOGGING_CONFIG,
        "evaluation": EVALUATION_CONFIG,
        "performance": PERFORMANCE_CONFIG,
    }

def validate_config() -> bool:
    """Validate that required configuration is present"""
    required_env_vars = ["TWITTER_BEARER_TOKEN"]
    missing_vars = [var for var in required_env_vars if not os.getenv(var)]
    
    if missing_vars:
        print(f"Warning: Missing required environment variables: {missing_vars}")
        return False
    
    return True
