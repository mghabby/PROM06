"""
Data processing utilities for Twitter data
"""

import logging
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd

logger = logging.getLogger(__name__)


class TwitterDataProcessor:
    """Process and clean Twitter data"""

    def __init__(self) -> None:
        """Initialize the data processor"""
        self.supported_languages = ["en"]  # English only for MVP

    def process_tweets_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process and clean the tweets DataFrame

        Args:
            df: Raw tweets DataFrame

        Returns:
            Processed DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            # Create a copy to avoid modifying original
            processed_df = df.copy()

            # Ensure datetime column exists
            if "created_at" in processed_df.columns:
                processed_df["datetime"] = pd.to_datetime(processed_df["created_at"])
                processed_df["date"] = processed_df["datetime"].dt.date
                processed_df["hour"] = processed_df["datetime"].dt.hour
                processed_df["day"] = processed_df["datetime"].dt.day_name()

            # Ensure engagement column exists
            if "engagement" not in processed_df.columns:
                processed_df["engagement"] = (
                    processed_df.get("nlikes", 0)
                    + processed_df.get("nretweets", 0)
                    + processed_df.get("nreplies", 0)
                )

            # Clean text data
            processed_df["tweet"] = processed_df["text"].apply(self._clean_tweet_text)

            # Extract hashtags
            if "hashtags" in processed_df.columns:
                processed_df["hashtags"] = processed_df["hashtags"].apply(
                    lambda x: x if isinstance(x, list) else []
                )
            else:
                processed_df["hashtags"] = [[]] * len(processed_df)

            # Extract mentions
            if "mentions" in processed_df.columns:
                processed_df["mentions"] = processed_df["mentions"].apply(
                    lambda x: x if isinstance(x, list) else []
                )
            else:
                processed_df["mentions"] = [[]] * len(processed_df)

            # Extract URLs
            if "urls" in processed_df.columns:
                processed_df["urls"] = processed_df["urls"].apply(
                    lambda x: x if isinstance(x, list) else []
                )
            else:
                processed_df["urls"] = [[]] * len(processed_df)

            # Extract media
            if "media" in processed_df.columns:
                processed_df["media"] = processed_df["media"].apply(
                    lambda x: x if isinstance(x, list) else []
                )
            else:
                processed_df["media"] = [[]] * len(processed_df)

            # Add content flags
            processed_df["has_hashtags"] = processed_df["hashtags"].apply(len) > 0
            processed_df["has_mentions"] = processed_df["mentions"].apply(len) > 0
            processed_df["has_urls"] = processed_df["urls"].apply(len) > 0
            processed_df["has_media"] = processed_df["media"].apply(len) > 0

            # Add language detection (simple check)
            processed_df["language"] = processed_df.get("lang", "en")

            # Filter by supported languages
            processed_df = processed_df[
                processed_df["language"].isin(self.supported_languages)
            ]

            # Remove duplicates based on tweet_id
            if "tweet_id" in processed_df.columns:
                processed_df = processed_df.drop_duplicates(subset=["tweet_id"])

            # Sort by datetime
            processed_df = processed_df.sort_values("datetime", ascending=False)

            logger.info(f"Processed {len(processed_df)} tweets")
            return processed_df

        except Exception as e:
            logger.error(f"Error processing tweets DataFrame: {e}")
            return df

    def _clean_tweet_text(self, text: Union[str, None]) -> str:
        """
        Clean tweet text

        Args:
            text: Raw tweet text

        Returns:
            Cleaned tweet text
        """
        if not isinstance(text, str):
            return ""

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text).strip()

        # Remove URLs (but keep hashtags and mentions)
        text = re.sub(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+",
            "",
            text,
        )

        # Remove extra whitespace again
        text = re.sub(r"\s+", " ", text).strip()

        return text

    def filter_by_date_range(
        self,
        df: pd.DataFrame,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Filter tweets by date range

        Args:
            df: Tweets DataFrame
            start_date: Start date for filtering
            end_date: End date for filtering

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            filtered_df = df.copy()

            # Ensure datetime column exists
            if "datetime" not in filtered_df.columns:
                logger.warning("No datetime column found for filtering")
                return filtered_df

            # Apply date filters
            if start_date:
                filtered_df = filtered_df[filtered_df["datetime"] >= start_date]

            if end_date:
                filtered_df = filtered_df[filtered_df["datetime"] <= end_date]

            logger.info(f"Filtered to {len(filtered_df)} tweets by date range")
            return filtered_df

        except Exception as e:
            logger.error(f"Error filtering by date range: {e}")
            return df

    def filter_by_geographic_region(
        self, df: pd.DataFrame, region: str = "worldwide"
    ) -> pd.DataFrame:
        """
        Filter tweets by geographic region

        Args:
            df: Tweets DataFrame
            region: Geographic region to filter by

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            filtered_df = df.copy()

            # For now, return all tweets (geographic filtering will be implemented later)
            if region == "worldwide":
                return filtered_df

            # TODO: Implement geographic filtering based on place data
            logger.info(
                f"Geographic filtering for region '{region}' not yet implemented"
            )
            return filtered_df

        except Exception as e:
            logger.error(f"Error filtering by geographic region: {e}")
            return df

    def filter_by_language(
        self, df: pd.DataFrame, languages: List[str] = None
    ) -> pd.DataFrame:
        """
        Filter tweets by language

        Args:
            df: Tweets DataFrame
            languages: List of language codes to keep

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            filtered_df = df.copy()

            if languages is None:
                languages = self.supported_languages

            # Filter by language
            filtered_df = filtered_df[filtered_df["language"].isin(languages)]

            logger.info(f"Filtered to {len(filtered_df)} tweets by language")
            return filtered_df

        except Exception as e:
            logger.error(f"Error filtering by language: {e}")
            return df

    def get_summary_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Get summary statistics for the tweets DataFrame

        Args:
            df: Tweets DataFrame

        Returns:
            Dictionary with summary statistics
        """
        if df is None or df.empty:
            return {}

        try:
            stats = {
                "total_tweets": len(df),
                "date_range": {
                    "start": df["datetime"].min(),
                    "end": df["datetime"].max(),
                },
                "engagement": {
                    "avg_likes": df["nlikes"].mean(),
                    "avg_retweets": df["nretweets"].mean(),
                    "avg_replies": df["nreplies"].mean(),
                    "avg_engagement": df["engagement"].mean(),
                },
                "content": {
                    "tweets_with_hashtags": df["has_hashtags"].sum(),
                    "tweets_with_mentions": df["has_mentions"].sum(),
                    "tweets_with_urls": df["has_urls"].sum(),
                    "tweets_with_media": df["has_media"].sum(),
                },
                "languages": df["language"].value_counts().to_dict(),
                "top_hashtags": self._get_top_hashtags(df),
                "hourly_distribution": df["hour"].value_counts().sort_index().to_dict(),
                "daily_distribution": df["day"].value_counts().to_dict(),
            }

            return stats

        except Exception as e:
            logger.error(f"Error calculating summary statistics: {e}")
            return {}

    def _get_top_hashtags(
        self, df: pd.DataFrame, top_n: int = 10
    ) -> List[Tuple[str, int]]:
        """
        Get top hashtags from tweets

        Args:
            df: Tweets DataFrame
            top_n: Number of top hashtags to return

        Returns:
            List of tuples (hashtag, count)
        """
        try:
            # Flatten hashtags
            all_hashtags = []
            for hashtags in df["hashtags"]:
                if isinstance(hashtags, list):
                    all_hashtags.extend(hashtags)

            # Count hashtags
            hashtag_counts = pd.Series(all_hashtags).value_counts()

            # Return top N
            return list(hashtag_counts.head(top_n).items())

        except Exception as e:
            logger.error(f"Error getting top hashtags: {e}")
            return []

    def export_to_csv(self, df: pd.DataFrame, filename: str) -> bool:
        """
        Export DataFrame to CSV file

        Args:
            df: DataFrame to export
            filename: Output filename

        Returns:
            True if successful, False otherwise
        """
        try:
            df.to_csv(filename, index=False)
            logger.info(f"Exported {len(df)} tweets to {filename}")
            return True

        except Exception as e:
            logger.error(f"Error exporting to CSV: {e}")
            return False

    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Validate data quality of the tweets DataFrame

        Args:
            df: Tweets DataFrame

        Returns:
            Dictionary with validation results
        """
        if df is None or df.empty:
            return {"status": "error", "message": "Empty DataFrame"}

        try:
            validation_results = {
                "status": "success",
                "total_tweets": len(df),
                "missing_data": {},
                "data_types": {},
                "quality_issues": [],
            }

            # Check for missing data
            for column in df.columns:
                missing_count = df[column].isnull().sum()
                if missing_count > 0:
                    validation_results["missing_data"][column] = missing_count

            # Check data types
            for column in df.columns:
                validation_results["data_types"][column] = str(df[column].dtype)

            # Check for quality issues
            if "text" in df.columns:
                empty_text = df["text"].str.strip().eq("").sum()
                if empty_text > 0:
                    validation_results["quality_issues"].append(
                        f"{empty_text} tweets with empty text"
                    )

            if "datetime" in df.columns:
                future_tweets = df[df["datetime"] > datetime.now()].shape[0]
                if future_tweets > 0:
                    validation_results["quality_issues"].append(
                        f"{future_tweets} tweets with future dates"
                    )

            return validation_results

        except Exception as e:
            logger.error(f"Error validating data quality: {e}")
            return {"status": "error", "message": str(e)}
