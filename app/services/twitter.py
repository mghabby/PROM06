"""
Twitter/X API v2 Service
Clean implementation with query builder, pagination, and rate limit handling
"""

import os
import time
import logging
from datetime import datetime, timedelta, timezone, time
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass

import tweepy
import pandas as pd

logger = logging.getLogger(__name__)

@dataclass
class TwitterBatch:
    """Container for Twitter API response"""
    records: List[Dict[str, Any]]
    places: Dict[str, Dict[str, Any]]
    since_id: Optional[str] = None
    rate_limited: bool = False
    retry_after: Optional[int] = None

@dataclass
class RateLimited:
    """Rate limit exception with retry info"""
    retry_at: datetime
    message: str

def build_query(term: str, lang: str) -> str:
    """Build tight query with noise reduction"""
    term = term.strip()
    # Allow "trump" or "#trump"
    base = f'({term}) -is:retweet -is:reply -is:quote lang:{lang}'
    return base

def _ensure_dt_utc(x, end=False):
    """Ensure datetime is timezone-aware UTC"""
    if isinstance(x, datetime):
        dt = x
    else:
        dt = datetime.combine(x, time.max if end else time.min)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    # recent search prefers whole seconds
    return dt.replace(microsecond=0)

def clamp_dates(start, end):
    """Clamp date window to Twitter recent-search bounds (≤7 days)"""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    start = _ensure_dt_utc(start, end=False)
    end = _ensure_dt_utc(end, end=True)
    
    # Recent search: last 7 days only
    min_start = end - timedelta(days=7)
    if start < min_start:
        start = min_start
    if end > now:
        end = now
    if start > end:
        start = end - timedelta(hours=1)
    
    return start, end

class TwitterService:
    """Clean Twitter API v2 service with improved pagination and rate limiting"""
    
    def __init__(self):
        """Initialize Twitter client"""
        self.bearer_token = os.environ.get("TWITTER_BEARER_TOKEN")
        if not self.bearer_token:
            raise ValueError("TWITTER_BEARER_TOKEN not found in environment")
        
        self.client = tweepy.Client(
            bearer_token=self.bearer_token,
            wait_on_rate_limit=False
        )
        
        # Rate limit tracking
        self.last_request_time = None
        self.request_count = 0
        self.since_ids = {}  # Track since_id per query
        self.last_rate_limit_log = 0  # Debounce rate limit logs
    
    def build_query(self, keyword: str, language: str = "en", 
                   country: Optional[str] = None) -> str:
        """Build optimized Twitter search query"""
        
        # Clean keyword
        if keyword.startswith("#"):
            hashtag = keyword
            keyword_part = f'"{keyword[1:]}"'
        else:
            hashtag = f"#{keyword.replace(' ', '')}"
            keyword_part = f'"{keyword}"'
        
        # Base query with noise reduction
        query_parts = [
            f"({hashtag} OR {keyword_part})",
            "-is:retweet",
            "-is:reply", 
            "-is:quote",
            f"lang:{language}"
        ]
        
        # Add geographic filter if specified
        if country:
            query_parts.append(f"place_country:{country}")
        
        return " ".join(query_parts)
    
    def cache_key(self, term: str, lang: str, n: int, start_dt: datetime, end_dt: datetime, country: str) -> str:
        """Build canonical cache key for deterministic caching"""
        return "|".join([
            term.strip().lower(),
            lang,
            str(int(n)),
            start_dt.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
            end_dt.astimezone(timezone.utc).replace(microsecond=0).isoformat(),
            country or "any",
        ])
    
    def get_since_id(self, key: str) -> Optional[str]:
        """Get since_id for incremental fetching"""
        return self.since_ids.get(key)
    
    def set_since_id(self, key: str, since_id: str):
        """Set since_id for incremental fetching"""
        self.since_ids[key] = since_id
        logger.info(f"Updated since_id for key {key}: {since_id}")
    
    def record_rate_limit(self, reset_epoch: int):
        """Record rate limit info"""
        retry_after = max(0, reset_epoch - int(time.time()))
        logger.warning(f"Rate limit recorded, resets in {retry_after} seconds")
    
    def search_tweets(self, keyword: str, start_date: datetime, end_date: datetime,
                     language: str = "en", country: Optional[str] = None,
                     max_tweets: int = 25, force_refresh: bool = False) -> Dict[str, Any]:
        """Search tweets with improved pagination and since_id support"""
        
        try:
            # Clamp dates to Twitter bounds
            start_date, end_date = clamp_dates(start_date, end_date)
            query = build_query(keyword, language)
            logger.info(f"Searching with query: {query}")
            logger.info(f"Date range: {start_date.isoformat()} to {end_date.isoformat()}")
            
            want = int(max_tweets)
            got = []
            
            key = self.cache_key(keyword, language, want, start_date, end_date, country)
            since_id = None if force_refresh else self.get_since_id(key)
            
            # Page size (≤100 for v2 recent), but use 25 to be polite
            page_size = min(want, 25)
            
            places = {}
            
            while len(got) < want:
                try:
                    res = self.client.search_recent_tweets(
                        query=query,
                        start_time=start_date.isoformat(),
                        end_time=end_date.isoformat(),
                        max_results=page_size,
                        since_id=since_id,
                        tweet_fields="created_at,lang,geo,public_metrics",
                        expansions="geo.place_id",
                        place_fields="country,country_code,place_type"
                    )
                    
                    items = res.data or []
                    if not items:
                        logger.info(f"No tweets returned for query: {query}")
                        break
                    
                    logger.info(f"Retrieved {len(items)} tweets from API")
                    
                    # Convert tweets to dict format
                    for tweet in items:
                        # Get place info if available
                        place_info = {}
                        if tweet.geo and tweet.geo.get("place_id"):
                            place_info = places.get(tweet.geo["place_id"], {})
                        
                        record = {
                            "id": tweet.id,
                            "text": tweet.text,
                            "created_at": tweet.created_at,
                            "lang": tweet.lang,
                            "public_metrics": tweet.public_metrics or {},
                            "place": place_info.get("full_name"),
                            "country": place_info.get("country"),
                            "country_code": place_info.get("country_code"),
                            "place_type": place_info.get("place_type"),
                            "geo": place_info.get("geo", {})
                        }
                        got.append(record)
                    
                    # Update since_id for next iteration
                    if items:
                        since_id = max(since_id or "0", str(max(tweet.id for tweet in items)))
                    
                    # Break if we got fewer items than requested (end of results)
                    if len(items) < page_size:
                        break
                        
                except tweepy.TooManyRequests as e:
                    retry_after = None
                    reset_epoch = None
                    
                    if hasattr(e, "response") and e.response:
                        headers = e.response.headers
                        retry_after = headers.get("retry-after")
                        reset_epoch = headers.get("x-rate-limit-reset")
                        
                        if retry_after and retry_after.isdigit():
                            retry_after = int(retry_after)
                        if reset_epoch and reset_epoch.isdigit():
                            reset_epoch = int(reset_epoch)
                    
                    # Log only once with 10s debounce
                    current_time = time.time()
                    if current_time - self.last_rate_limit_log > 10:
                        logger.warning(f"Rate limited: {e}")
                        self.last_rate_limit_log = current_time
                    
                    return {
                        "status": "rate_limited",
                        "tweets": got,
                        "includes": places,
                        "newest_id": since_id,
                        "rate_limit": {
                            "resets_in": retry_after or 60,
                            "reset_epoch": reset_epoch
                        }
                    }
            
            # Remember last since_id so next run is incremental
            if got:
                self.set_since_id(key, since_id)
            
            logger.info(f"Retrieved {len(got)} tweets")
            return {
                "status": "ok",
                "tweets": got,
                "includes": places,
                "newest_id": since_id,
                "rate_limit": None
            }
            
        except tweepy.Unauthorized:
            logger.error("Twitter API unauthorized - check bearer token")
            return {
                "status": "error",
                "error": "Unauthorized - check bearer token",
                "tweets": [],
                "includes": {},
                "newest_id": since_id,
                "rate_limit": None
            }
            
        except tweepy.Forbidden:
            logger.error("Twitter API forbidden - check permissions")
            return {
                "status": "error",
                "error": "Forbidden - check permissions",
                "tweets": [],
                "includes": {},
                "newest_id": since_id,
                "rate_limit": None
            }
            
        except Exception as e:
            logger.error(f"Twitter API error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "tweets": [],
                "includes": {},
                "newest_id": since_id,
                "rate_limit": None
            }
    
    def check_connection(self) -> Tuple[bool, str]:
        """Lightweight connection check"""
        try:
            # Smallest possible call
            resp = self.client.search_recent_tweets(
                query="openai -is:retweet", 
                max_results=10
            )
            
            if resp and getattr(resp, "meta", {}).get("result_count", 0) >= 0:
                return True, "Twitter API reachable"
            else:
                return False, "Twitter API reachable but returned no data"
                
        except tweepy.TooManyRequests:
            return False, "Rate limited by Twitter (429). Please wait and try again."
        except tweepy.Unauthorized:
            return False, "Unauthorized (401). Check your bearer token."
        except tweepy.Forbidden:
            return False, "Forbidden (403). Your key plan may not allow this endpoint."
        except Exception as e:
            return False, f"Unexpected error: {e}"
