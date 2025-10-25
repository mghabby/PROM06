"""
Data Normalization Pipeline
Parse and normalize tweets to standardized DataFrame format
"""

import pandas as pd
import numpy as np
import ast
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

def normalize_tweets(tweets_data: List[Dict[str, Any]]) -> pd.DataFrame:
    """Normalize raw tweet data to standardized DataFrame"""
    
    if not tweets_data:
        return pd.DataFrame()
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame(tweets_data)
        
        # Ensure datetime column
        df = _ensure_datetime(df, "created_at")
        
        # Normalize public metrics
        df = _ensure_public_metrics(df)
        
        # Normalize geographic data
        df = _normalize_geographic_data(df)
        
        # Add standard columns
        df = _add_standard_columns(df)
        
        # Clean text
        df = _clean_text(df)
        
        logger.info(f"Normalized {len(df)} tweets")
        return df
        
    except Exception as e:
        logger.error(f"Failed to normalize tweets: {e}")
        return pd.DataFrame()

def _ensure_datetime(df: pd.DataFrame, col: str = "created_at") -> pd.DataFrame:
    """Ensure datetime column is properly formatted"""
    if col in df.columns and not np.issubdtype(df[col].dtype, np.datetime64):
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df

def _ensure_public_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize Twitter's public_metrics into numeric columns"""
    
    if "public_metrics" not in df.columns:
        # Add default metrics columns
        for col in ["likes", "retweets", "replies", "quotes"]:
            df[col] = 0
        df["engagement"] = 0
        return df
    
    def _parse_metrics(x):
        """Parse metrics from various formats"""
        if isinstance(x, dict):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except Exception:
                return {}
        return {}
    
    # Parse metrics
    metrics_series = df["public_metrics"].apply(_parse_metrics)
    metrics_df = pd.json_normalize(metrics_series)
    
    # Standardize column names
    column_mapping = {
        "like_count": "likes",
        "retweet_count": "retweets", 
        "reply_count": "replies",
        "quote_count": "quotes"
    }
    
    metrics_df = metrics_df.rename(columns=column_mapping)
    
    # Ensure all expected columns exist
    for col in ["likes", "retweets", "replies", "quotes"]:
        if col not in metrics_df.columns:
            metrics_df[col] = 0
    
    # Calculate engagement
    metrics_df["engagement"] = metrics_df[["likes", "retweets", "replies", "quotes"]].sum(axis=1)
    
    # Drop original public_metrics and join normalized metrics
    df = df.drop(columns=["public_metrics"]).join(metrics_df)
    
    return df

def _normalize_geographic_data(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize geographic data from place information"""
    
    # Extract coordinates if available
    if "geo" in df.columns:
        df["lat"] = df["geo"].apply(lambda x: x.get("coordinates", {}).get("coordinates", [None, None])[1] if isinstance(x, dict) else None)
        df["lon"] = df["geo"].apply(lambda x: x.get("coordinates", {}).get("coordinates", [None, None])[0] if isinstance(x, dict) else None)
    else:
        df["lat"] = None
        df["lon"] = None
    
    # Ensure country columns exist
    for col in ["country", "country_code", "place_type"]:
        if col not in df.columns:
            df[col] = None
    
    return df

def _add_standard_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add standard columns expected by the UI"""
    
    # Date columns
    if "created_at" in df.columns:
        df["date"] = df["created_at"].dt.date
        df["hour"] = df["created_at"].dt.hour
        df["day"] = df["created_at"].dt.day_name()
    else:
        df["date"] = None
        df["hour"] = None
        df["day"] = None
    
    # Language normalization
    if "lang" in df.columns:
        df["language"] = df["lang"]
    elif "language" not in df.columns:
        df["language"] = "en"  # Default
    
    # Place normalization
    if "place" in df.columns:
        df["location"] = df["place"]
    elif "location" not in df.columns:
        df["location"] = None
    
    # Add missing columns with defaults
    standard_columns = {
        "timezone": "UTC",
        "hashtags": [],
        "urls": [],
        "photos": [],
        "video": 0,
        "link": ""
    }
    
    for col, default_value in standard_columns.items():
        if col not in df.columns:
            df[col] = default_value
    
    return df

def _clean_text(df: pd.DataFrame) -> pd.DataFrame:
    """Clean tweet text"""
    
    if "text" not in df.columns:
        return df
    
    # Basic text cleaning
    df["text"] = df["text"].str.replace(r'\s+', ' ', regex=True)  # Normalize whitespace
    df["text"] = df["text"].str.strip()  # Remove leading/trailing whitespace
    
    return df

def get_data_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Get summary statistics for the dataset"""
    
    if df.empty:
        return {
            "total_tweets": 0,
            "avg_engagement": 0,
            "top_language": "en",
            "latest_tweet": None,
            "date_range": None
        }
    
    summary = {
        "total_tweets": len(df),
        "avg_engagement": df["engagement"].mean() if "engagement" in df.columns else 0,
        "top_language": df["language"].value_counts().index[0] if "language" in df.columns else "en",
        "latest_tweet": df["created_at"].max() if "created_at" in df.columns else None
    }
    
    # Date range
    if "created_at" in df.columns and not df["created_at"].isna().all():
        summary["date_range"] = {
            "start": df["created_at"].min(),
            "end": df["created_at"].max()
        }
    else:
        summary["date_range"] = None
    
    return summary
