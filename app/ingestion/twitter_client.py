"""
Twitter API v2 client for data collection
"""

import logging
import sys
import time
from datetime import datetime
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


class TwitterAPIClient:
    """Twitter API v2 client with rate limiting and error handling"""

    def __init__(self) -> None:
        """Initialize the Twitter API client"""
        self.config = get_config()
        self.api_config = self.config["twitter_api"]

        # Initialize Tweepy client
        self.client = tweepy.Client(
            bearer_token=self.api_config["bearer_token"], wait_on_rate_limit=True
        )

        # Rate limiting settings
        self.max_results = self.api_config["max_results"]
        self.rate_limit_wait = self.api_config["rate_limit_wait"]

        # Track API usage
        self.request_count = 0
        self.last_request_time = None

    def _handle_rate_limit(self) -> None:
        """Handle rate limiting"""
        if self.last_request_time:
            time_since_last = time.time() - self.last_request_time
            if time_since_last < 1:  # Minimum 1 second between requests
                time.sleep(1 - time_since_last)

        self.last_request_time = time.time()
        self.request_count += 1

    def _validate_config(self) -> bool:
        """Validate that required configuration is present"""
        if not self.api_config["bearer_token"]:
            logger.error("Twitter Bearer Token not found in configuration")
            return False
        return True

    def search_tweets_by_hashtag(
        self,
        hashtag: str,
        max_tweets: int = 100,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        lang: str = "en",
    ) -> List[Dict[str, Any]]:
        """
        Search tweets by hashtag using Twitter API v2

        Args:
            hashtag: Hashtag to search for (with or without #)
            max_tweets: Maximum number of tweets to retrieve
            start_time: Start time for search (optional)
            end_time: End time for search (optional)
            lang: Language code (default: "en")

        Returns:
            List of tweet dictionaries or empty list if error
        """
        if not self._validate_config():
            return []

        try:
            # Clean hashtag
            if not hashtag.startswith("#"):
                hashtag = f"#{hashtag}"

            # Prepare query
            query = f"{hashtag} lang:{lang}"

            # Add time constraints if provided
            if start_time:
                query += f" since:{start_time.strftime('%Y-%m-%d')}"
            if end_time:
                query += f" until:{end_time.strftime('%Y-%m-%d')}"

            logger.info(f"Searching for tweets with query: {query}")

            # Search tweets
            tweets_data = []
            tweet_fields = [
                "created_at",
                "text",
                "lang",
                "public_metrics",
                "geo",
                "place",
                "entities",
            ]

            # Handle rate limiting
            self._handle_rate_limit()

            # Search tweets
            response = self.client.search_recent_tweets(
                query=query,
                max_results=min(max_tweets, self.max_results),
                tweet_fields=tweet_fields,
                expansions=["geo.place_id"],
            )

            if not response.data:
                logger.warning("No tweets found for the given query")
                return []

            # Process tweets
            for tweet in response.data:
                tweet_dict = self._process_tweet(tweet)
                if tweet_dict:
                    tweets_data.append(tweet_dict)

            logger.info(f"Successfully retrieved {len(tweets_data)} tweets")
            return tweets_data

        except tweepy.TooManyRequests:
            logger.error(
                "Rate limit exceeded. Please wait before making more requests."
            )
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

    def search_tweets_by_keyword(
        self,
        keyword: str,
        max_tweets: int = 100,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        lang: str = "en",
    ) -> List[Dict[str, Any]]:
        """
        Search tweets by keyword using Twitter API v2

        Args:
            keyword: Keyword to search for
            max_tweets: Maximum number of tweets to retrieve
            start_time: Start time for search (optional)
            end_time: End time for search (optional)
            lang: Language code (default: "en")

        Returns:
            List of tweet dictionaries or empty list if error
        """
        if not self._validate_config():
            return []

        try:
            # Prepare query
            query = f"{keyword} lang:{lang}"

            # Add time constraints if provided
            if start_time:
                query += f" since:{start_time.strftime('%Y-%m-%d')}"
            if end_time:
                query += f" until:{end_time.strftime('%Y-%m-%d')}"

            logger.info(f"Searching for tweets with query: {query}")

            # Search tweets
            tweets_data = []
            tweet_fields = [
                "created_at",
                "text",
                "lang",
                "public_metrics",
                "geo",
                "place",
                "entities",
            ]

            # Handle rate limiting
            self._handle_rate_limit()

            # Search tweets
            response = self.client.search_recent_tweets(
                query=query,
                max_results=min(max_tweets, self.max_results),
                tweet_fields=tweet_fields,
                expansions=["geo.place_id"],
            )

            if not response.data:
                logger.warning("No tweets found for the given query")
                return []

            # Process tweets
            for tweet in response.data:
                tweet_dict = self._process_tweet(tweet)
                if tweet_dict:
                    tweets_data.append(tweet_dict)

            logger.info(f"Successfully retrieved {len(tweets_data)} tweets")
            return tweets_data

        except tweepy.TooManyRequests:
            logger.error(
                "Rate limit exceeded. Please wait before making more requests."
            )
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

    def get_user_tweets(
        self,
        username: str,
        max_tweets: int = 100,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
    ) -> Optional[pd.DataFrame]:
        """
        Get tweets from a specific user using Twitter API v2

        Args:
            username: Username to get tweets from (with or without @)
            max_tweets: Maximum number of tweets to retrieve
            start_time: Start time for search (optional)
            end_time: End time for search (optional)

        Returns:
            List of tweet dictionaries or empty list if error
        """
        if not self._validate_config():
            return []

        try:
            # Clean username
            if username.startswith("@"):
                username = username[1:]

            # Get user ID
            user = self.client.get_user(username=username)
            if not user.data:
                logger.error(f"User {username} not found")
                return []

            user_id = user.data.id

            # Prepare parameters
            tweet_fields = [
                "created_at",
                "text",
                "lang",
                "public_metrics",
                "geo",
                "place",
                "entities",
            ]

            # Handle rate limiting
            self._handle_rate_limit()

            # Get user tweets
            response = self.client.get_users_tweets(
                id=user_id,
                max_results=min(max_tweets, self.max_results),
                tweet_fields=tweet_fields,
                expansions=["geo.place_id"],
                start_time=start_time,
                end_time=end_time,
            )

            if not response.data:
                logger.warning(f"No tweets found for user {username}")
                return []

            # Process tweets
            tweets_data = []
            for tweet in response.data:
                tweet_dict = self._process_tweet(tweet)
                if tweet_dict:
                    tweets_data.append(tweet_dict)

            # Convert to DataFrame
            df = pd.DataFrame(tweets_data)

            if df.empty:
                logger.warning("No valid tweets found after processing")
                return []

            logger.info(f"Successfully retrieved {len(df)} tweets from user {username}")
            return df

        except tweepy.TooManyRequests:
            logger.error(
                "Rate limit exceeded. Please wait before making more requests."
            )
            return []
        except tweepy.Unauthorized:
            logger.error("Unauthorized access. Please check your API credentials.")
            return []
        except tweepy.Forbidden:
            logger.error("Forbidden access. Please check your API permissions.")
            return []
        except Exception as e:
            logger.error(f"Error getting user tweets: {e}")
            return []

    def _process_tweet(self, tweet: Any) -> Dict[str, Any]:
        """
        Process a single tweet and extract relevant data

        Args:
            tweet: Tweet object from Twitter API

        Returns:
            Dictionary with processed tweet data
        """
        try:
            # Extract basic tweet data
            tweet_dict = {
                "tweet_id": tweet.id,
                "text": tweet.text,
                "created_at": tweet.created_at,
                "lang": tweet.lang,
                "nlikes": tweet.public_metrics["like_count"],
                "nretweets": tweet.public_metrics["retweet_count"],
                "nreplies": tweet.public_metrics["reply_count"],
                "engagement": tweet.public_metrics["like_count"]
                + tweet.public_metrics["retweet_count"]
                + tweet.public_metrics["reply_count"],
            }

            # Extract hashtags
            hashtags = []
            if tweet.entities and "hashtags" in tweet.entities:
                hashtags = [tag["tag"] for tag in tweet.entities["hashtags"]]
            tweet_dict["hashtags"] = hashtags

            # Extract mentions
            mentions = []
            if tweet.entities and "mentions" in tweet.entities:
                mentions = [
                    mention["username"] for mention in tweet.entities["mentions"]
                ]
            tweet_dict["mentions"] = mentions

            # Extract URLs
            urls = []
            if tweet.entities and "urls" in tweet.entities:
                urls = [url["expanded_url"] for url in tweet.entities["urls"]]
            tweet_dict["urls"] = urls

            # Extract media
            media = []
            if tweet.entities and "media" in tweet.entities:
                media = [m["url"] for m in tweet.entities["media"]]
            tweet_dict["media"] = media

            # Extract geographic data (if available)
            if tweet.geo:
                tweet_dict["geo"] = tweet.geo
            else:
                tweet_dict["geo"] = None

            if tweet.place:
                tweet_dict["place"] = tweet.place.full_name if tweet.place else None
            else:
                tweet_dict["place"] = None

            # Add derived fields
            tweet_dict["datetime"] = tweet.created_at
            tweet_dict["date"] = tweet.created_at.date()
            tweet_dict["hour"] = tweet.created_at.hour
            tweet_dict["day"] = tweet.created_at.strftime("%A")

            # Add content flags
            tweet_dict["has_hashtags"] = len(hashtags) > 0
            tweet_dict["has_mentions"] = len(mentions) > 0
            tweet_dict["has_urls"] = len(urls) > 0
            tweet_dict["has_media"] = len(media) > 0

            return tweet_dict

        except Exception as e:
            logger.error(f"Error processing tweet {tweet.id}: {e}")
            return {}

    def get_rate_limit_status(self) -> Dict[str, Any]:
        """
        Get current rate limit status

        Returns:
            Dictionary with rate limit information
        """
        try:
            # Handle rate limiting
            self._handle_rate_limit()

            # Get rate limit status
            response = self.client.get_rate_limit_status()

            return {"status": "success", "data": response}

        except Exception as e:
            logger.error(f"Error getting rate limit status: {e}")
            return {"status": "error", "message": str(e)}

    def test_connection(self) -> bool:
        """
        Test the Twitter API connection

        Returns:
            True if connection successful, False otherwise
        """
        try:
            # Handle rate limiting
            self._handle_rate_limit()

            # Test with a simple search
            self.client.search_recent_tweets(query="test", max_results=10)

            return True

        except Exception as e:
            logger.error(f"Twitter API connection test failed: {e}")
            return False
