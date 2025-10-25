"""
Advanced filtering utilities for Twitter data
"""

import logging
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from geopy.geocoders import Nominatim

logger = logging.getLogger(__name__)


class GeographicFilter:
    """Geographic filtering utilities"""

    def __init__(self):
        """Initialize geographic filter"""
        self.geocoder = Nominatim(user_agent="emotion-dashboard")

        # Define geographic regions with bounding boxes
        self.regions = {
            "worldwide": {"name": "Worldwide", "bbox": None, "countries": []},
            "uk": {
                "name": "United Kingdom",
                "bbox": {"north": 60.9, "south": 49.8, "east": 1.8, "west": -8.2},
                "countries": ["GB", "UK"],
            },
            "us": {
                "name": "United States",
                "bbox": {"north": 71.4, "south": 18.9, "east": -66.9, "west": -179.1},
                "countries": ["US", "USA"],
            },
            "europe": {
                "name": "Europe",
                "bbox": {"north": 71.0, "south": 35.0, "east": 45.0, "west": -25.0},
                "countries": [
                    "DE",
                    "FR",
                    "IT",
                    "ES",
                    "NL",
                    "BE",
                    "AT",
                    "CH",
                    "SE",
                    "NO",
                    "DK",
                    "FI",
                ],
            },
            "asia": {
                "name": "Asia",
                "bbox": {"north": 75.0, "south": -10.0, "east": 180.0, "west": 60.0},
                "countries": [
                    "CN",
                    "JP",
                    "KR",
                    "IN",
                    "TH",
                    "SG",
                    "MY",
                    "ID",
                    "PH",
                    "VN",
                ],
            },
            "africa": {
                "name": "Africa",
                "bbox": {"north": 37.5, "south": -35.0, "east": 51.4, "west": -17.0},
                "countries": [
                    "ZA",
                    "NG",
                    "EG",
                    "KE",
                    "MA",
                    "TN",
                    "DZ",
                    "GH",
                    "ET",
                    "UG",
                ],
            },
            "oceania": {
                "name": "Oceania",
                "bbox": {"north": -10.0, "south": -50.0, "east": 180.0, "west": 110.0},
                "countries": [
                    "AU",
                    "NZ",
                    "FJ",
                    "PG",
                    "NC",
                    "VU",
                    "SB",
                    "TO",
                    "WS",
                    "KI",
                ],
            },
            "south_america": {
                "name": "South America",
                "bbox": {"north": 12.0, "south": -56.0, "east": -34.0, "west": -82.0},
                "countries": [
                    "BR",
                    "AR",
                    "CL",
                    "CO",
                    "PE",
                    "VE",
                    "EC",
                    "BO",
                    "PY",
                    "UY",
                    "GY",
                    "SR",
                ],
            },
            "north_america": {
                "name": "North America",
                "bbox": {"north": 85.0, "south": 7.0, "east": -52.0, "west": -180.0},
                "countries": [
                    "US",
                    "CA",
                    "MX",
                    "GT",
                    "CU",
                    "JM",
                    "HT",
                    "DO",
                    "HN",
                    "NI",
                    "CR",
                    "PA",
                ],
            },
        }

    def get_available_regions(self) -> Dict[str, str]:
        """Get list of available regions"""
        return {key: value["name"] for key, value in self.regions.items()}

    def filter_by_region(self, df: pd.DataFrame, region: str) -> pd.DataFrame:
        """
        Filter tweets by geographic region

        Args:
            df: Tweets DataFrame
            region: Region code to filter by

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        if region == "worldwide":
            return df

        if region not in self.regions:
            logger.warning(f"Unknown region: {region}")
            return df

        try:
            region_info = self.regions[region]
            filtered_df = df.copy()

            # Filter by place if available
            if "place" in filtered_df.columns:
                filtered_df = self._filter_by_place(filtered_df, region_info)

            # Filter by geo coordinates if available
            if "geo" in filtered_df.columns:
                filtered_df = self._filter_by_coordinates(filtered_df, region_info)

            # Filter by country code if available
            if "country_code" in filtered_df.columns:
                filtered_df = self._filter_by_country_code(filtered_df, region_info)

            logger.info(f"Filtered to {len(filtered_df)} tweets for region {region}")
            return filtered_df

        except Exception as e:
            logger.error(f"Error filtering by region {region}: {e}")
            return df

    def _filter_by_place(self, df: pd.DataFrame, region_info: Dict) -> pd.DataFrame:
        """Filter by place information"""
        try:
            if region_info["bbox"] is None:
                return df

            # Simple place name matching (can be enhanced with geocoding)
            place_keywords = {
                "uk": [
                    "london",
                    "manchester",
                    "birmingham",
                    "glasgow",
                    "edinburgh",
                    "cardiff",
                    "belfast",
                ],
                "us": [
                    "new york",
                    "los angeles",
                    "chicago",
                    "houston",
                    "phoenix",
                    "philadelphia",
                    "san antonio",
                ],
                "europe": [
                    "paris",
                    "berlin",
                    "madrid",
                    "rome",
                    "amsterdam",
                    "vienna",
                    "zurich",
                    "stockholm",
                ],
                "asia": [
                    "tokyo",
                    "beijing",
                    "seoul",
                    "mumbai",
                    "singapore",
                    "bangkok",
                    "kuala lumpur",
                ],
                "africa": [
                    "cairo",
                    "lagos",
                    "johannesburg",
                    "nairobi",
                    "casablanca",
                    "tunis",
                    "algiers",
                ],
                "oceania": [
                    "sydney",
                    "melbourne",
                    "auckland",
                    "wellington",
                    "brisbane",
                    "perth",
                    "adelaide",
                ],
                "south_america": [
                    "sao paulo",
                    "buenos aires",
                    "santiago",
                    "bogota",
                    "lima",
                    "caracas",
                ],
                "north_america": [
                    "mexico city",
                    "toronto",
                    "vancouver",
                    "montreal",
                    "guatemala city",
                ],
            }

            # Get region name for keyword matching
            region_name = region_info["name"].lower()
            for region_key, keywords in place_keywords.items():
                if region_key in region_name or any(
                    keyword in region_name for keyword in keywords
                ):
                    # Filter tweets containing these place names
                    mask = df["place"].str.contains(
                        "|".join(keywords), case=False, na=False
                    )
                    return df[mask]

            return df

        except Exception as e:
            logger.error(f"Error filtering by place: {e}")
            return df

    def _filter_by_coordinates(
        self, df: pd.DataFrame, region_info: Dict
    ) -> pd.DataFrame:
        """Filter by geographic coordinates"""
        try:
            if region_info["bbox"] is None:
                return df

            bbox = region_info["bbox"]
            filtered_df = df.copy()

            # Extract coordinates from geo column
            def extract_coordinates(geo_data):
                if geo_data is None or pd.isna(geo_data):
                    return None, None

                try:
                    if isinstance(geo_data, dict):
                        if "coordinates" in geo_data:
                            coords = geo_data["coordinates"]
                            if isinstance(coords, list) and len(coords) >= 2:
                                return coords[1], coords[0]  # lat, lon
                    elif isinstance(geo_data, str):
                        # Try to parse coordinate string
                        coords = re.findall(r"-?\d+\.?\d*", geo_data)
                        if len(coords) >= 2:
                            return float(coords[0]), float(coords[1])
                except (ValueError, IndexError):
                    pass

                return None, None

            # Apply coordinate filtering
            coordinates = filtered_df["geo"].apply(extract_coordinates)
            filtered_df["lat"] = coordinates.apply(lambda x: x[0])
            filtered_df["lon"] = coordinates.apply(lambda x: x[1])

            # Filter by bounding box
            mask = (
                (filtered_df["lat"] >= bbox["south"])
                & (filtered_df["lat"] <= bbox["north"])
                & (filtered_df["lon"] >= bbox["west"])
                & (filtered_df["lon"] <= bbox["east"])
            )

            return filtered_df[mask]

        except Exception as e:
            logger.error(f"Error filtering by coordinates: {e}")
            return df

    def _filter_by_country_code(
        self, df: pd.DataFrame, region_info: Dict
    ) -> pd.DataFrame:
        """Filter by country code"""
        try:
            if not region_info["countries"]:
                return df

            # Filter by country codes
            mask = df["country_code"].isin(region_info["countries"])
            return df[mask]

        except Exception as e:
            logger.error(f"Error filtering by country code: {e}")
            return df


class DateRangeFilter:
    """Date range filtering utilities"""

    def __init__(self):
        """Initialize date range filter"""
        self.preset_ranges = {
            "last_hour": {"name": "Last Hour", "delta": timedelta(hours=1)},
            "last_24h": {"name": "Last 24 Hours", "delta": timedelta(hours=24)},
            "last_3d": {"name": "Last 3 Days", "delta": timedelta(days=3)},
            "last_week": {"name": "Last Week", "delta": timedelta(weeks=1)},
            "last_month": {"name": "Last Month", "delta": timedelta(days=30)},
            "last_3months": {"name": "Last 3 Months", "delta": timedelta(days=90)},
            "last_year": {"name": "Last Year", "delta": timedelta(days=365)},
        }

    def get_preset_ranges(self) -> Dict[str, str]:
        """Get list of preset date ranges"""
        return {key: value["name"] for key, value in self.preset_ranges.items()}

    def filter_by_date_range(
        self,
        df: pd.DataFrame,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        preset: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Filter tweets by date range

        Args:
            df: Tweets DataFrame
            start_date: Start date for filtering
            end_date: End date for filtering
            preset: Preset date range

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            filtered_df = df.copy()

            # Handle preset ranges
            if preset and preset in self.preset_ranges:
                end_date = datetime.now()
                start_date = end_date - self.preset_ranges[preset]["delta"]

            # Ensure datetime column exists
            if "datetime" not in filtered_df.columns:
                if "created_at" in filtered_df.columns:
                    filtered_df["datetime"] = pd.to_datetime(filtered_df["created_at"])
                else:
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

    def get_date_range_stats(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get date range statistics"""
        if df is None or df.empty or "datetime" not in df.columns:
            return {}

        try:
            min_date = df["datetime"].min()
            max_date = df["datetime"].max()
            date_range = max_date - min_date

            return {
                "start_date": min_date,
                "end_date": max_date,
                "range_days": date_range.days,
                "range_hours": date_range.total_seconds() / 3600,
                "total_tweets": len(df),
            }

        except Exception as e:
            logger.error(f"Error getting date range stats: {e}")
            return {}


class LanguageFilter:
    """Language filtering utilities"""

    def __init__(self):
        """Initialize language filter"""
        self.supported_languages = {
            "en": "English",
            "es": "Spanish",
            "fr": "French",
            "de": "German",
            "it": "Italian",
            "pt": "Portuguese",
            "ru": "Russian",
            "ja": "Japanese",
            "ko": "Korean",
            "zh": "Chinese",
            "ar": "Arabic",
            "hi": "Hindi",
        }

        # Language detection patterns (simple regex-based)
        self.language_patterns = {
            "en": r"\b(the|and|or|but|in|on|at|to|for|of|with|by)\b",
            "es": r"\b(el|la|los|las|y|o|pero|en|con|por|para|de)\b",
            "fr": r"\b(le|la|les|et|ou|mais|dans|sur|avec|par|pour|de)\b",
            "de": r"\b(der|die|das|und|oder|aber|in|auf|mit|von|für|zu)\b",
            "it": r"\b(il|la|i|le|e|o|ma|in|su|con|da|per|di)\b",
            "pt": r"\b(o|a|os|as|e|ou|mas|em|com|por|para|de)\b",
            "ru": r"\b(и|или|но|в|на|с|по|для|от|до|из)\b",
            "ja": r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FAF]",
            "ko": r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]",
            "zh": r"[\u4E00-\u9FAF]",
            "ar": r"[\u0600-\u06FF]",
            "hi": r"[\u0900-\u097F]",
        }

    def get_supported_languages(self) -> Dict[str, str]:
        """Get list of supported languages"""
        return self.supported_languages.copy()

    def filter_by_language(
        self, df: pd.DataFrame, languages: List[str]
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

            # Filter by language column if available
            if "lang" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["lang"].isin(languages)]
            elif "language" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["language"].isin(languages)]
            else:
                # Try to detect language from text
                filtered_df = self._detect_and_filter_language(filtered_df, languages)

            logger.info(f"Filtered to {len(filtered_df)} tweets by language")
            return filtered_df

        except Exception as e:
            logger.error(f"Error filtering by language: {e}")
            return df

    def _detect_and_filter_language(
        self, df: pd.DataFrame, languages: List[str]
    ) -> pd.DataFrame:
        """Detect language from text and filter"""
        try:
            if "text" not in df.columns:
                return df

            def detect_language(text):
                if not isinstance(text, str):
                    return "unknown"

                text_lower = text.lower()
                scores = {}

                for lang_code, pattern in self.language_patterns.items():
                    matches = len(re.findall(pattern, text_lower, re.IGNORECASE))
                    scores[lang_code] = matches

                if scores:
                    return max(scores, key=scores.get)
                return "unknown"

            # Detect language for each tweet
            df["detected_lang"] = df["text"].apply(detect_language)

            # Filter by detected languages
            return df[df["detected_lang"].isin(languages)]

        except Exception as e:
            logger.error(f"Error detecting language: {e}")
            return df


class RealTimeFilterPipeline:
    """Real-time filtering pipeline"""

    def __init__(self):
        """Initialize the filtering pipeline"""
        self.geo_filter = GeographicFilter()
        self.date_filter = DateRangeFilter()
        self.lang_filter = LanguageFilter()

        # Filtering history for analytics
        self.filter_history = []

    def apply_filters(
        self,
        df: pd.DataFrame,
        region: str = "worldwide",
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        preset_date: Optional[str] = None,
        languages: List[str] = None,
        min_engagement: int = 0,
        min_length: int = 0,
        max_length: int = 280,
    ) -> pd.DataFrame:
        """
        Apply all filters to the DataFrame

        Args:
            df: Tweets DataFrame
            region: Geographic region to filter by
            start_date: Start date for filtering
            end_date: End date for filtering
            preset_date: Preset date range
            languages: List of languages to keep
            min_engagement: Minimum engagement threshold
            min_length: Minimum tweet length
            max_length: Maximum tweet length

        Returns:
            Filtered DataFrame
        """
        if df is None or df.empty:
            return df

        try:
            filtered_df = df.copy()
            original_count = len(filtered_df)

            # Apply geographic filter
            if region != "worldwide":
                filtered_df = self.geo_filter.filter_by_region(filtered_df, region)

            # Apply date range filter
            if start_date or end_date or preset_date:
                filtered_df = self.date_filter.filter_by_date_range(
                    filtered_df, start_date, end_date, preset_date
                )

            # Apply language filter
            if languages:
                filtered_df = self.lang_filter.filter_by_language(
                    filtered_df, languages
                )

            # Apply engagement filter
            if min_engagement > 0 and "engagement" in filtered_df.columns:
                filtered_df = filtered_df[filtered_df["engagement"] >= min_engagement]

            # Apply length filters
            if "text" in filtered_df.columns:
                if min_length > 0:
                    filtered_df = filtered_df[
                        filtered_df["text"].str.len() >= min_length
                    ]
                if max_length < 280:
                    filtered_df = filtered_df[
                        filtered_df["text"].str.len() <= max_length
                    ]

            # Log filtering results
            final_count = len(filtered_df)
            filter_stats = {
                "timestamp": datetime.now(),
                "original_count": original_count,
                "final_count": final_count,
                "filters_applied": {
                    "region": region,
                    "date_range": (
                        f"{start_date} to {end_date}"
                        if start_date or end_date
                        else preset_date
                    ),
                    "languages": languages,
                    "min_engagement": min_engagement,
                    "min_length": min_length,
                    "max_length": max_length,
                },
                "reduction_percentage": (
                    ((original_count - final_count) / original_count * 100)
                    if original_count > 0
                    else 0
                ),
            }

            self.filter_history.append(filter_stats)
            logger.info(f"Filtering complete: {original_count} -> {final_count} tweets")

            return filtered_df

        except Exception as e:
            logger.error(f"Error applying filters: {e}")
            return df

    def get_filter_statistics(self) -> Dict[str, Any]:
        """Get filtering statistics"""
        if not self.filter_history:
            return {}

        try:
            total_filters = len(self.filter_history)
            avg_reduction = np.mean(
                [f["reduction_percentage"] for f in self.filter_history]
            )

            # Most common filters
            regions = [f["filters_applied"]["region"] for f in self.filter_history]
            region_counts = pd.Series(regions).value_counts()

            return {
                "total_filters_applied": total_filters,
                "average_reduction_percentage": avg_reduction,
                "most_common_regions": region_counts.head(5).to_dict(),
                "last_filter_timestamp": (
                    self.filter_history[-1]["timestamp"]
                    if self.filter_history
                    else None
                ),
            }

        except Exception as e:
            logger.error(f"Error getting filter statistics: {e}")
            return {}

    def clear_history(self):
        """Clear filtering history"""
        self.filter_history = []
        logger.info("Filter history cleared")
