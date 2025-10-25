"""
Data Schemas
TypedDict and Pydantic models for type safety
"""

from typing import Dict, Any, List, Optional, Union
from datetime import datetime
from dataclasses import dataclass

@dataclass
class TweetRecord:
    """Standardized tweet record"""
    id: str
    text: str
    created_at: datetime
    lang: str
    country: Optional[str] = None
    country_code: Optional[str] = None
    place_type: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    likes: int = 0
    retweets: int = 0
    replies: int = 0
    quotes: int = 0
    engagement: int = 0
    sentiment: Optional[str] = None
    sentiment_score: Optional[float] = None
    emotion: Optional[str] = None
    emotion_score: Optional[float] = None

@dataclass
class TwitterBatch:
    """Twitter API response batch"""
    records: List[Dict[str, Any]]
    places: Dict[str, Dict[str, Any]]
    since_id: Optional[str] = None
    rate_limited: bool = False
    retry_after: Optional[int] = None

@dataclass
class SearchParams:
    """Search parameters"""
    keyword: str
    start_date: datetime
    end_date: datetime
    language: str = "en"
    country: Optional[str] = None
    max_tweets: int = 25
    force_refresh: bool = False

@dataclass
class AnalysisResults:
    """Analysis results container"""
    tweets: List[TweetRecord]
    sentiment_distribution: Dict[str, int]
    emotion_distribution: Dict[str, int]
    data_summary: Dict[str, Any]
    source: str  # "live", "cached", "demo"
