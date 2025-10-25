"""
Proper Twitter API error handling with rate limit detection and retry-after support
"""

import time
import tweepy
from dataclasses import dataclass
from typing import Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class APICheckResult:
    ok: bool
    message: str
    retry_after: Optional[int] = None  # seconds until next allowed call


def check_connection(client: tweepy.Client) -> APICheckResult:
    """
    Lightweight check using a 1-tweet query instead of calling it on every rerun.
    """
    try:
        # Smallest possible call
        resp = client.search_recent_tweets(query="openai -is:retweet", max_results=10)
        if resp and getattr(resp, "meta", {}).get("result_count", 0) >= 0:
            return APICheckResult(ok=True, message="Twitter API reachable.")
        return APICheckResult(ok=False, message="Twitter API reachable but returned no data.")
        
    except tweepy.TooManyRequests as e:
        # Respect rate limit if header present
        retry_after = None
        if hasattr(e, "response") and e.response is not None:
            ra = e.response.headers.get("retry-after")
            if ra and ra.isdigit():
                retry_after = int(ra)
            else:
                # x-rate-limit-reset is an epoch seconds timestamp
                reset = e.response.headers.get("x-rate-limit-reset")
                if reset and reset.isdigit():
                    retry_after = max(0, int(reset) - int(time.time()))
        return APICheckResult(
            ok=False, 
            message="Rate limited by Twitter (429). Please wait and try again.", 
            retry_after=retry_after
        )

    except tweepy.Unauthorized:
        return APICheckResult(ok=False, message="Unauthorised (401). Check your bearer token.")
    except tweepy.Forbidden:
        return APICheckResult(ok=False, message="Forbidden (403). Your key plan may not allow this endpoint.")
    except Exception as e:
        return APICheckResult(ok=False, message=f"Unexpected error: {e}")


def search_tweets_keyword_optimized(
    client: tweepy.Client, 
    keyword: str, 
    max_items: int = 25, 
    per_page: int = 25, 
    lang: str = "en",
    start_time=None, 
    end_time=None
):
    """
    Optimized search with pagination and proper rate limit handling
    """
    query = f"{keyword} -is:retweet"
    if lang:
        query += f" lang:{lang}"

    params = {
        "query": query,
        "tweet_fields": ["created_at", "lang", "public_metrics", "geo"],
        "expansions": ["geo.place_id"],
        "place_fields": ["id", "full_name", "country", "geo"],
        "max_results": min(per_page, 100),
        "start_time": start_time,
        "end_time": end_time,
    }

    items, count = [], 0
    try:
        for page in tweepy.Paginator(client.search_recent_tweets, **params, limit=10):
            if not page or not getattr(page, "data", None):
                break
                
            places = {p["id"]: p for p in (page.includes.get("places", []) or [])}
            for t in page.data:
                geo = {}
                if t.geo and t.geo.get("place_id"):
                    geo = places.get(t.geo["place_id"], {})
                    
                items.append({
                    "id": t.id,
                    "text": t.text,
                    "created_at": t.created_at,
                    "lang": t.lang,
                    "public_metrics": getattr(t, "public_metrics", {}),
                    "place": geo.get("full_name"),
                    "country": geo.get("country"),
                    "bbox": (geo.get("geo") or {}).get("bbox"),
                })
                count += 1
                if count >= max_items:
                    return items
                    
    except tweepy.TooManyRequests as e:
        raise  # caught higher up and shown as a 429 with wait message
    except Exception as e:
        logger.error(f"Error in search_tweets_keyword_optimized: {e}")
        raise
        
    return items


def load_sample_data():
    """
    Load demo sample data for rate limit fallback
    """
    return [
        {
            "id": "demo_1",
            "text": "AI is transforming healthcare with amazing breakthroughs in diagnosis and treatment.",
            "created_at": "2025-10-25T10:00:00Z",
            "lang": "en",
            "public_metrics": {"like_count": 45, "retweet_count": 12, "reply_count": 8},
            "place": "San Francisco, CA",
            "country": "United States",
            "engagement": 65
        },
        {
            "id": "demo_2", 
            "text": "Climate change requires immediate action from all nations to prevent catastrophic consequences.",
            "created_at": "2025-10-25T09:30:00Z",
            "lang": "en",
            "public_metrics": {"like_count": 78, "retweet_count": 23, "reply_count": 15},
            "place": "New York, NY",
            "country": "United States",
            "engagement": 116
        },
        {
            "id": "demo_3",
            "text": "The latest tech innovations are making our lives more connected and efficient than ever.",
            "created_at": "2025-10-25T09:00:00Z", 
            "lang": "en",
            "public_metrics": {"like_count": 32, "retweet_count": 7, "reply_count": 4},
            "place": "London, UK",
            "country": "United Kingdom",
            "engagement": 43
        },
        {
            "id": "demo_4",
            "text": "Education technology is revolutionizing how students learn and teachers teach worldwide.",
            "created_at": "2025-10-25T08:45:00Z",
            "lang": "en", 
            "public_metrics": {"like_count": 56, "retweet_count": 18, "reply_count": 9},
            "place": "Toronto, ON",
            "country": "Canada",
            "engagement": 83
        },
        {
            "id": "demo_5",
            "text": "Renewable energy sources are becoming more affordable and accessible to communities globally.",
            "created_at": "2025-10-25T08:15:00Z",
            "lang": "en",
            "public_metrics": {"like_count": 41, "retweet_count": 14, "reply_count": 6},
            "place": "Berlin, Germany", 
            "country": "Germany",
            "engagement": 61
        }
    ]
