"""
Smoke tests for emotion-insights-ai application
Minimal tests to verify core functionality
"""

import pytest
import pandas as pd
from datetime import datetime, timezone, time
from app.data.normalize import normalize_tweets, apply_country_filter
from app.services.twitter import build_query, clamp_dates, _ensure_dt_utc


def test_dates_normalize():
    """Test date normalization to UTC"""
    
    # Test date to UTC conversion
    test_date = datetime(2025, 10, 25).date()
    start_utc = _ensure_dt_utc(test_date, end=False)
    end_utc = _ensure_dt_utc(test_date, end=True)
    
    assert start_utc.tzinfo == timezone.utc
    assert end_utc.tzinfo == timezone.utc
    assert start_utc.hour == 0
    assert end_utc.hour == 23
    
    # Test datetime to UTC conversion
    test_datetime = datetime(2025, 10, 25, 12, 30, 45)
    dt_utc = _ensure_dt_utc(test_datetime)
    
    assert dt_utc.tzinfo == timezone.utc
    assert dt_utc.hour == 12


def test_cache_key_stable():
    """Test cache key stability"""
    
    from app.services.twitter import TwitterService
    
    # Create service instance
    service = TwitterService()
    
    # Test cache key generation
    key1 = service.cache_key("AI", "en", 25, 
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             "US")
    
    key2 = service.cache_key("AI", "en", 25,
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             "US")
    
    # Keys should be identical
    assert key1 == key2
    
    # Test case insensitivity
    key3 = service.cache_key("ai", "en", 25,
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             datetime(2025, 10, 25, tzinfo=timezone.utc),
                             "US")
    
    assert key1 == key3


def test_soft_geo_filter():
    """Test soft geo filtering"""
    
    # Test data with geo info
    test_data = [
        {"id": "1", "text": "Tweet 1", "country_code": "US"},
        {"id": "2", "text": "Tweet 2", "country_code": "UK"},
        {"id": "3", "text": "Tweet 3", "country_code": "US"},
    ]
    
    df = pd.DataFrame(test_data)
    
    # Test filtering with matches
    filtered_df = apply_country_filter(df, "US")
    assert len(filtered_df) == 2
    assert all(filtered_df["country_code"] == "US")
    
    # Test filtering with no matches (should return original)
    filtered_df = apply_country_filter(df, "CA")
    assert len(filtered_df) == 3  # Should keep all tweets
    
    # Test with no country_code column (should return original)
    df_no_geo = df.drop(columns=["country_code"])
    filtered_df = apply_country_filter(df_no_geo, "US")
    assert len(filtered_df) == 3  # Should keep all tweets
    
    # Test with "Any" country (should return original)
    filtered_df = apply_country_filter(df, "Any")
    assert len(filtered_df) == 3


def test_normalize_tweets():
    """Test tweet normalization"""
    
    # Test empty input
    empty_df = normalize_tweets([])
    assert isinstance(empty_df, pd.DataFrame)
    assert len(empty_df) == 0
    
    # Test None input
    none_df = normalize_tweets(None)
    assert isinstance(none_df, pd.DataFrame)
    assert len(none_df) == 0
    
    # Test valid input
    test_tweets = [
        {
            "id": "123",
            "text": "Test tweet",
            "created_at": "2025-10-25T10:00:00Z",
            "lang": "en",
            "public_metrics": {
                "like_count": 10,
                "retweet_count": 5,
                "reply_count": 2,
                "quote_count": 1
            }
        }
    ]
    
    df = normalize_tweets(test_tweets)
    assert len(df) == 1
    assert "engagement" in df.columns
    assert df["engagement"].iloc[0] == 18  # 10+5+2+1


def test_build_query():
    """Test query building"""
    
    query = build_query("AI", "en")
    assert "-is:retweet" in query
    assert "-is:reply" in query
    assert "-is:quote" in query
    assert "lang:en" in query
    assert "AI" in query


def test_clamp_dates():
    """Test date clamping"""
    
    now = datetime.now(timezone.utc)
    start = now - pd.Timedelta(days=10)  # Too far back
    end = now + pd.Timedelta(days=1)     # In the future
    
    clamped_start, clamped_end = clamp_dates(start, end)
    
    # Should be clamped to 7 days back
    assert (clamped_end - clamped_start).days <= 7
    assert clamped_end <= now
    assert clamped_start.tzinfo == timezone.utc
    assert clamped_end.tzinfo == timezone.utc


if __name__ == "__main__":
    # Run tests
    test_dates_normalize()
    test_cache_key_stable()
    test_soft_geo_filter()
    test_normalize_tweets()
    test_build_query()
    test_clamp_dates()
    print("✅ All smoke tests passed!")
