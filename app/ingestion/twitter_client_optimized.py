"""
Optimized Twitter API v2 client with proper timeout, pagination, and termination logic
"""

import logging
import sys
import time
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import tweepy

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OptimizedTwitterAPIClient:
    """Optimized Twitter API v2 client with timeout, pagination, and proper termination"""

    def __init__(self) -> None:
        """Initialize the Twitter API client"""
        self.config = get_config()
        self.api_config = self.config["twitter_api"]

        # Initialize Tweepy client with timeout and proper settings
        self.client = tweepy.Client(
            bearer_token=os.environ.get("TWITTER_BEARER_TOKEN") or self.api_config["bearer_token"],
            wait_on_rate_limit=False,  # Don't wait, handle manually
            timeout=30,  # 30 second timeout
        )

        # Rate limiting settings
        self.max_results = min(self.api_config["max_results"], 50)  # Cap at 50
        self.rate_limit_wait = self.api_config["rate_limit_wait"]

        # Track API usage
        self.request_count = 0
        self.last_request_time = None

    def _handle_rate_limit(self) -> None:
        """Handle rate limiting with timeout"""
        if self.last_request_time:
            time_since_last = time.time() - self.last_request_time
            if time_since_last < 1:  # Minimum 1 second between requests
                time.sleep(1 - time_since_last)

        self.last_request_time = time.time()
        self.request_count += 1

    def _validate_config(self) -> bool:
        """Validate that required configuration is present"""
        bearer_token = os.environ.get("TWITTER_BEARER_TOKEN") or self.api_config["bearer_token"]
        if not bearer_token:
            logger.error("Twitter Bearer Token not found in configuration or environment")
            return False
        return True

    def test_connection(self) -> bool:
        """
        Test the Twitter API connection with timeout
        """
        try:
            # Handle rate limiting
            self._handle_rate_limit()

            # Test with a simple search
            response = self.client.search_recent_tweets(
                query="test", 
                max_results=10,
                tweet_fields=["created_at", "text"]
            )
            
            return True

        except Exception as e:
            logger.error(f"Twitter API connection test failed: {e}")
            return False

    def search_tweets_by_keyword_optimized(
        self,
        keyword: str,
        max_tweets: int = 25,  # Reduced default
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        lang: str = "en",
    ) -> List[Dict[str, Any]]:
        """
        Optimized search tweets by keyword with proper pagination and termination
        """
        if not self._validate_config():
            return []

        try:
            # Prepare query with better constraints
            query = f"{keyword} lang:{lang}"
            
            # Add recent time constraint (last 7 days) if not specified
            if not start_time:
                start_time = datetime.now() - timedelta(days=7)
            if not end_time:
                end_time = datetime.now()
            
            query += f" since:{start_time.strftime('%Y-%m-%d')}"
            query += f" until:{end_time.strftime('%Y-%m-%d')}"

            logger.info(f"Searching for tweets with query: {query}")

            # Search tweets with pagination and proper termination
            tweets, next_token, pages = [], None, 0
            target = min(max_tweets, self.max_results, 25)  # Cap at 25
            
            # Search loop with proper termination
            while len(tweets) < target and pages < 5:  # Max 5 pages
                # Handle rate limiting
                self._handle_rate_limit()
                
                # Search tweets with limited fields
                tweet_fields = [
                    "created_at",
                    "text",
                    "lang",
                    "public_metrics",
                ]
                
                try:
                    # Make API call
                    resp = self.client.search_recent_tweets(
                        query=query,
                        max_results=min(25, target - len(tweets)),  # Don't exceed target
                        tweet_fields=tweet_fields,
                        next_token=next_token,
                    )
                    
                    # Extract data
                    data = resp.data or []
                    tweets.extend(data)
                    
                    # Get next token
                    next_token = (resp.meta or {}).get("next_token")
                    pages += 1
                    
                    # Check if we should terminate
                    result_count = (resp.meta or {}).get("result_count", 0)
                    if result_count == 0 or not next_token:
                        logger.info(f"No more results available. Breaking pagination loop.")
                        break
                        
                    logger.info(f"Page {pages}: Got {len(data)} tweets, total: {len(tweets)}")
                    
                except tweepy.TooManyRequests:
                    logger.error("Rate limit exceeded. Stopping search.")
                    break
                except Exception as e:
                    logger.error(f"Error in search loop: {e}")
                    break

            logger.info(f"Search completed: {len(tweets)} tweets in {pages} pages")
            
            # Process tweets
            processed_tweets = []
            for tweet in tweets:
                tweet_dict = self._process_tweet_optimized(tweet)
                if tweet_dict:
                    processed_tweets.append(tweet_dict)

            logger.info(f"Successfully processed {len(processed_tweets)} tweets")
            return processed_tweets

        except tweepy.TooManyRequests:
            logger.error("Rate limit exceeded. Please wait before making more requests.")
            return []
        except tweepy.Unauthorized:
            logger.error("Unauthorized access. Please check your API credentials.")
            return []
        except tweepy.Forbidden:
            logger.error("Forbidden access. Please check your API permissions.")
            return []
        except Exception as e:
            logger.error(f"Error searching tweets: {e}")
            return []

    def _process_tweet_optimized(self, tweet: Any) -> Dict[str, Any]:
        """
        Process tweet data with optimized field extraction
        """
        try:
            # Extract basic fields
            tweet_dict = {
                "id": tweet.id,
                "text": tweet.text,
                "created_at": tweet.created_at,
                "lang": getattr(tweet, 'lang', 'en'),
            }

            # Extract metrics if available
            if hasattr(tweet, 'public_metrics') and tweet.public_metrics:
                metrics = tweet.public_metrics
                tweet_dict.update({
                    "nlikes": metrics.get('like_count', 0),
                    "nretweets": metrics.get('retweet_count', 0),
                    "nreplies": metrics.get('reply_count', 0),
                    "engagement": (
                        metrics.get('like_count', 0) + 
                        metrics.get('retweet_count', 0) + 
                        metrics.get('reply_count', 0)
                    ),
                })
            else:
                tweet_dict.update({
                    "nlikes": 0,
                    "nretweets": 0,
                    "nreplies": 0,
                    "engagement": 0,
                })

            # Add computed fields
            tweet_dict.update({
                "hashtags": [],
                "urls": [],
                "place": "",
                "day": tweet.created_at.strftime('%A') if tweet.created_at else 'Unknown',
                "hour": tweet.created_at.hour if tweet.created_at else 0,
            })

            return tweet_dict

        except Exception as e:
            logger.error(f"Error processing tweet: {e}")
            return None
