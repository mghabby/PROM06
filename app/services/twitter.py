"""
Twitter/X API v2 Service
Clean implementation with query builder, pagination, and rate limit handling
"""

import os
import time
import logging
from datetime import datetime, timedelta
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

class TwitterService:
    """Clean Twitter API v2 service"""
    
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
    
    def search_tweets(self, keyword: str, start_date: datetime, end_date: datetime,
                     language: str = "en", country: Optional[str] = None,
                     max_tweets: int = 25, force_refresh: bool = False) -> Optional[TwitterBatch]:
        """Search tweets with full error handling"""
        
        try:
            # Build query
            query = self.build_query(keyword, language, country)
            logger.info(f"Searching with query: {query}")
            
            # Convert dates to ISO format
            start_time = start_date.isoformat() + "Z"
            end_time = end_date.isoformat() + "Z"
            
            # Minimal fields to reduce quota cost
            tweet_fields = ["created_at", "lang", "geo", "public_metrics"]
            expansions = ["geo.place_id"]
            place_fields = ["full_name", "country", "country_code", "geo", "place_type"]
            
            # Search with pagination
            tweets = []
            places = {}
            
            paginator = tweepy.Paginator(
                self.client.search_recent_tweets,
                query=query,
                tweet_fields=tweet_fields,
                expansions=expansions,
                place_fields=place_fields,
                max_results=min(25, max_tweets),
                start_time=start_time,
                end_time=end_time,
                limit=10  # Max 10 pages
            )
            
            for page in paginator:
                if not page.data:
                    break
                
                # Collect tweets
                tweets.extend(page.data)
                
                # Collect places
                if page.includes and page.includes.get("places"):
                    for place in page.includes["places"]:
                        places[place["id"]] = place
                
                if len(tweets) >= max_tweets:
                    break
            
            # Get newest tweet ID for since_id tracking
            since_id = None
            if tweets:
                since_id = str(max(tweet.id for tweet in tweets))
            
            # Convert tweets to dict format
            records = []
            for tweet in tweets:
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
                records.append(record)
            
            logger.info(f"Retrieved {len(records)} tweets")
            return TwitterBatch(
                records=records,
                places=places,
                since_id=since_id
            )
            
        except tweepy.TooManyRequests as e:
            # Handle rate limiting
            retry_after = None
            if hasattr(e, "response") and e.response:
                retry_after = e.response.headers.get("retry-after")
                if retry_after and retry_after.isdigit():
                    retry_after = int(retry_after)
            
            logger.warning(f"Rate limited: {e}")
            return TwitterBatch(
                records=[],
                places={},
                rate_limited=True,
                retry_after=retry_after
            )
            
        except tweepy.Unauthorized:
            logger.error("Twitter API unauthorized - check bearer token")
            return None
            
        except tweepy.Forbidden:
            logger.error("Twitter API forbidden - check permissions")
            return None
            
        except Exception as e:
            logger.error(f"Twitter API error: {e}")
            return None
    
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
