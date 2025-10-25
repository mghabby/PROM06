"""
Data Normalization Pipeline
Parse and normalize tweets to standardized DataFrame format - BULLETPROOF VERSION
"""

import pandas as pd
import numpy as np
import ast
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

def normalize_tweets(records):
    """Normalize raw tweet data to standardized DataFrame - BULLETPROOF"""
    
    # Hard guard for None / [] / wrong shapes
    if not records:
        logger.info("normalize_tweets: empty records, returning empty DataFrame")
        return pd.DataFrame(columns=[
            "id", "text", "created_at", "lang", "place_id",
            "likes", "retweets", "replies", "quotes", "engagement",
            "country", "country_code", "place_type"
        ])

    if isinstance(records, dict):  # single item
        records = [records]

    try:
        df = pd.DataFrame(records)
        if df.empty:
            logger.info("normalize_tweets: DataFrame is empty after creation")
            return df
    except Exception as e:
        logger.error(f"normalize_tweets: failed to create DataFrame: {e}")
        return pd.DataFrame(columns=[
            "id", "text", "created_at", "lang", "place_id",
            "likes", "retweets", "replies", "quotes", "engagement",
            "country", "country_code", "place_type"
        ])

    # created_at → datetime (UTC)
    if "created_at" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["created_at"]):
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce", utc=True)

    # public_metrics → columns + engagement
    if "public_metrics" in df.columns:
        pm = df["public_metrics"].apply(lambda x: x or {})
        df["likes"] = pm.apply(lambda d: d.get("like_count", 0))
        df["retweets"] = pm.apply(lambda d: d.get("retweet_count", 0))
        df["replies"] = pm.apply(lambda d: d.get("reply_count", 0))
        df["quotes"] = pm.apply(lambda d: d.get("quote_count", 0))
    
    # Ensure all metric columns exist
    for col in ["likes", "retweets", "replies", "quotes"]:
        if col not in df.columns:
            df[col] = 0
    
    df["engagement"] = df[["likes", "retweets", "replies", "quotes"]].sum(axis=1)

    # geo / place expansion (safe defaults)
    for c in ["country", "country_code", "place_type"]:
        if c not in df.columns:
            df[c] = pd.NA

    # Ensure required columns exist
    required_columns = ["id", "text", "created_at", "lang"]
    for col in required_columns:
        if col not in df.columns:
            if col == "id":
                df[col] = [f"tweet_{i}" for i in range(len(df))]
            elif col == "text":
                df[col] = ""
            elif col == "created_at":
                df[col] = pd.Timestamp.now(tz='UTC')
            elif col == "lang":
                df[col] = "en"

    logger.info(f"normalize_tweets: successfully normalized {len(df)} tweets")
    return df

def apply_country_filter(df: pd.DataFrame, country: str) -> pd.DataFrame:
    """Apply soft country filter - only filter if matches exist, otherwise keep original"""
    if country in (None, "", "Any") or df.empty:
        return df
    
    if "country_code" not in df.columns:
        logger.info("No country_code column found, skipping geo filter")
        return df  # no geo on these tweets; don't zero out results
    
    mask = df["country_code"].fillna("").str.upper().eq(country.upper())
    
    # only filter if at least 1 match; otherwise, keep original df
    if mask.any():
        filtered_df = df[mask]
        logger.info(f"Applied country filter '{country}': {len(filtered_df)}/{len(df)} tweets")
        return filtered_df
    else:
        logger.info(f"No tweets found for country '{country}', keeping all {len(df)} tweets")
        return df
