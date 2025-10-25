"""
Optimized dashboard with proper rate limit handling, caching, and debouncing
"""

import streamlit as st
import pandas as pd
import time
import os
import numpy as np
import ast
import json
from typing import Optional, Dict, Any, List
import logging

# Import the optimized utilities
from app.ingestion.api_utils import check_connection, search_tweets_keyword_optimized, load_sample_data
import tweepy

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@st.cache_resource
def _live_cache():
    """Simple in-memory cache for live tweet results"""
    return {}


@st.cache_data(ttl=900)  # 15 minutes
def cached_results_df(query: str, lang: str, n: int,
                      start: Optional[str], end: Optional[str], region: Optional[str],
                      raw_records: List[Dict]) -> pd.DataFrame:
    """Cache DataFrame results for 15 minutes to avoid repeat API calls"""
    # Only transforms → deterministic & cacheable
    df = pd.DataFrame(raw_records)
    return df


@st.cache_resource
def _since_store():
    """Persisted store for last seen tweet IDs per query"""
    return {}


def _live_key(query: str, lang: str, n: int, start: Optional[str] = None, end: Optional[str] = None, region: Optional[str] = None):
    """Build cache key for live results"""
    return f"q={query}|lang={lang}|n={n}|start={start}|end={end}|region={region}"


def _qkey(query: str, lang: str, n: int, start: Optional[str] = None, end: Optional[str] = None, region: Optional[str] = None):
    """Build stable key per query for since_id tracking"""
    return f"q={query}|lang={lang}|n={n}|start={start}|end={end}|region={region}"


def _save_live(cache: dict, key: str, df: pd.DataFrame):
    """Save live results to cache"""
    cache[key] = df.to_json(orient="records")


def _load_live(cache: dict, key: str) -> Optional[pd.DataFrame]:
    """Load live results from cache"""
    js = cache.get(key)
    if not js:
        return None
    return pd.DataFrame(json.loads(js))


def fetch_keyword_with_since(client: tweepy.Client, query: str, *, lang: str, max_items: int,
                             start_time=None, end_time=None):
    """Fetch tweets with since_id to only get new tweets"""
    store = _since_store()
    key = _qkey(query, lang, max_items, start_time, end_time, region=None)
    since_id = store.get(key)  # may be None

    # minimal fields to reduce quota cost
    tweet_fields = ["created_at", "lang", "public_metrics"]
    full_query = f"{query} lang:{lang} -is:retweet"

    tweets = []
    try:
        paginator = tweepy.Paginator(
            client.search_recent_tweets,
            query=full_query,
            tweet_fields=tweet_fields,
            max_results=min(25, max_items),
            start_time=start_time,
            end_time=end_time,
            since_id=since_id,           # ← only newer than last time
        )

        for page in paginator:
            if not page.data:
                break
            tweets.extend(page.data)
            if len(tweets) >= max_items:
                break

        # update since_id to the newest tweet id we just saw
        if tweets:
            newest_id = max(t.id for t in tweets)
            store[key] = str(newest_id)
            logger.info(f"Updated since_id for query '{query}': {newest_id}")

    except Exception as e:
        logger.error(f"Error in fetch_keyword_with_since: {e}")
        raise

    return tweets


def _ensure_datetime(df: pd.DataFrame, col: str = "created_at") -> pd.DataFrame:
    """Ensure datetime column is properly formatted for .dt accessor"""
    if col in df.columns and not np.issubdtype(df[col].dtype, np.datetime64):
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def _ensure_public_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalise Twitter's public_metrics into numeric columns:
    likes, retweets, replies, quotes, and a total 'engagement'.
    Handles dicts or stringified dicts; fills missing with 0.
    """
    if "public_metrics" not in df.columns:
        for c in ("likes", "retweets", "replies", "quotes"):
            df[c] = 0
        df["engagement"] = 0
        return df

    def _parse_metrics(x):
        if isinstance(x, dict):
            return x
        if isinstance(x, str):
            try:
                return ast.literal_eval(x)
            except Exception:
                return {}
        return {}

    metrics_series = df["public_metrics"].apply(_parse_metrics)
    metrics = pd.json_normalize(metrics_series)

    # Standard column names
    metrics = metrics.rename(columns={
        "like_count": "likes",
        "retweet_count": "retweets",
        "reply_count": "replies",
        "quote_count": "quotes",
    })

    # Ensure all expected cols exist
    for c in ("likes", "retweets", "replies", "quotes"):
        if c not in metrics.columns:
            metrics[c] = 0

    df = df.drop(columns=["public_metrics"]).join(metrics)
    df["engagement"] = df[["likes", "retweets", "replies", "quotes"]].sum(axis=1)
    return df


@st.cache_resource
def get_client(token: str):
    """Cached Twitter client to prevent recreation"""
    return tweepy.Client(bearer_token=token, wait_on_rate_limit=False)


@st.cache_data(ttl=900)  # cache the result for 15 minutes
def cached_connection_check(_client):
    """Cached connection check to prevent API hammering"""
    return check_connection(_client)


def safe_fetch_tweets(keyword: str, limit: int) -> tuple[List[Dict[str, Any]], str]:
    """
    Safe tweet fetching with live cache fallback
    Returns (tweets_data, source) where source is 'live', 'cached-live', or 'demo'
    """
    try:
        # Get Twitter client
        token = os.environ.get("TWITTER_BEARER_TOKEN")
        if not token:
            st.error("❌ Twitter Bearer Token not found in environment variables")
            return load_sample_data(), "demo"
            
        client = get_client(token)
        
        # Build cache key
        cache = _live_cache()
        key = _live_key(keyword, "en", limit)
        
        # Try to fetch live tweets with since_id (incremental)
        tweets = fetch_keyword_with_since(
            client=client,
            query=keyword,
            lang="en",
            max_items=limit
        )
        
        # If successful, save to cache
        if tweets:
            df = pd.DataFrame(tweets)
            df = _ensure_datetime(df, "created_at")
            df = _ensure_public_metrics(df)
            _save_live(cache, key, df)
            return tweets, "live"
        else:
            # No tweets found, try cached live data
            cached_live = _load_live(cache, key)
            if cached_live is not None and not cached_live.empty:
                return cached_live.to_dict('records'), "cached-live"
            else:
                return load_sample_data(), "demo"
        
    except tweepy.TooManyRequests:
        # Rate limited - try cached live data first
        cache = _live_cache()
        key = _live_key(keyword, "en", limit)
        cached_live = _load_live(cache, key)
        
        if cached_live is not None and not cached_live.empty:
            st.info("🗂️ Rate limit hit — showing your last LIVE results for this query.")
            return cached_live.to_dict('records'), "cached-live"
        else:
            st.warning("📎 Rate limit hit — no previous live cache found. Showing demo sample.")
            return load_sample_data(), "demo"
    except Exception as e:
        logger.error(f"Error in safe_fetch_tweets: {e}")
        st.warning("⚠️ Error fetching tweets — showing demo sample.")
        return load_sample_data(), "demo"


def fetch_tweets_by_keyword_fixed(keyword: str, limit: int) -> Optional[pd.DataFrame]:
    """
    Fixed fetch tweets by keyword with proper error handling and demo fallback
    """
    try:
        s = time.time()
        
        # Get Twitter client and test connection
        token = os.environ.get("TWITTER_BEARER_TOKEN")
        if not token:
            st.error("❌ Twitter Bearer Token not found in environment variables")
            return None
            
        client = get_client(token)
        
        # Test connection with caching
        with st.status("🔎 Testing Twitter API connection...", expanded=False):
            res = cached_connection_check(client)
            
        if res.ok:
            st.success(res.message)
        else:
            if "429" in res.message or "Rate limited" in res.message:
                if res.retry_after is not None and res.retry_after > 0:
                    mins = int(res.retry_after // 60) or 1
                    st.warning(f"Rate limit reached. Try again in ≈ {mins} minute(s).")
                else:
                    st.warning("Rate limit reached. Try again shortly.")
            else:
                st.error(res.message)
            
            # Show demo data instead of failing completely
            st.info("📎 Showing demo sample data instead of live tweets.")
            tweets_data = load_sample_data()
            
            # Convert to DataFrame
            querydata = pd.DataFrame(tweets_data)
            
            # Ensure datetime column is properly formatted
            querydata = _ensure_datetime(querydata, "created_at")
            
            # Normalize public metrics
            querydata = _ensure_public_metrics(querydata)
            
            e = time.time()
            st.warning(f"📎 Demo sample - Showing {len(querydata)} sample tweets (not live data)")
            
            return querydata
        
        # If connection is OK, proceed with live data
        st.info(f"🔍 Searching for tweets containing '{keyword}'...")
        
        # Use progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Update progress
        progress_bar.progress(25)
        status_text.text("📡 Making API request...")
        
        # Search tweets by keyword with reduced limit
        actual_limit = min(limit, 25)  # Cap at 25 for free tier
        
        # Safe fetch with live cache fallback
        tweets_data, source = safe_fetch_tweets(keyword, actual_limit)
        
        progress_bar.progress(50)
        status_text.text("📊 Processing tweet data...")
        
        if not tweets_data:
            st.warning("⚠️ No tweets returned (rate limit, strict query, or timeout). Try fewer tweets or another term.")
            return None
        
        # Use cached results if not forcing refresh
        if force_refresh:
            st.caption("🔄 Bypassing cached results...")
        
        # Convert to DataFrame using cache
        querydata = cached_results_df(
            query=keyword,
            lang="en", 
            n=actual_limit,
            start=None,
            end=None,
            region=None,
            raw_records=tweets_data
        )
        
        if querydata.empty:
            st.warning("⚠️ No valid tweets found after processing")
            return None
        
        # Ensure datetime column is properly formatted
        querydata = _ensure_datetime(querydata, "created_at")
        
        # Normalize public metrics
        querydata = _ensure_public_metrics(querydata)
        
        # Show cache status
        if not force_refresh:
            st.caption("⚡ Served from results cache (≤15 min) when available.")
        
        # Guard if some rows have invalid dates
        if querydata["created_at"].isna().all():
            st.warning("No valid timestamps in this batch; time-based charts will be hidden.")
        else:
            # Now it's safe to use .dt
            querydata["date"] = querydata["created_at"].dt.date
        
        progress_bar.progress(75)
        status_text.text("🔄 Finalizing data...")
        
        # Add missing columns with default values
        required_columns = [
            "date", "timezone", "place", "tweet", "language", "hashtags", 
            "day", "hour", "link", "urls", "photos", "video", 
            "nlikes", "nreplies", "nretweets"
        ]
        
        # Rename text to tweet for consistency
        if "text" in querydata.columns:
            querydata = querydata.rename(columns={"text": "tweet"})
        
        # Add missing columns
        for col in required_columns:
            if col not in querydata.columns:
                if col == "date":
                    querydata[col] = querydata.get("created_at", pd.Timestamp.now()).dt.date
                elif col == "timezone":
                    querydata[col] = "UTC"
                elif col == "link":
                    querydata[col] = ""
                elif col == "photos":
                    querydata[col] = [[] for _ in range(len(querydata))]
                elif col == "video":
                    querydata[col] = 0
                elif col in ["nlikes", "nreplies", "nretweets"]:
                    querydata[col] = 0
                else:
                    querydata[col] = 0
        
        # Ensure engagement is calculated
        if "engagement" not in querydata.columns:
            querydata["engagement"] = (
                querydata.get("nreplies", 0) + 
                querydata.get("nretweets", 0) +
                querydata.get("nlikes", 0)
            )
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        e = time.time()
        
        # Show source badge
        if source == "live":
            st.success(f"✅ Live tweets - Successfully fetched {len(querydata)} tweets in {e-s:.2f} seconds")
        elif source == "cached-live":
            st.info(f"🗂️ Cached LIVE tweets - Showing {len(querydata)} tweets from last successful run")
        else:
            st.warning(f"📎 Demo sample - Showing {len(querydata)} sample tweets (not live data)")
        
        # Clear progress indicators
        time.sleep(1)
        progress_bar.empty()
        status_text.empty()
        
        return querydata

    except Exception as e:
        st.error(f"❌ Error fetching tweets: {e}")
        logger.error(f"Error in fetch_tweets_by_keyword_fixed: {e}")
        return None


def main():
    """
    Main dashboard function with proper error handling, caching, and debouncing
    """
    st.title("🧠 Real-Time Social Media Emotion & Sentiment Dashboard")
    st.markdown("**Analysing emotions and sentiment in social media posts**")
    
    # Sidebar for controls
    st.sidebar.header("🔧 Search Controls")
    
    # Search type selection
    search_type = st.sidebar.selectbox(
        "Select Search Type", ["Keyword", "Username"], index=0
    )
    
    # Search input
    if search_type == "Username":
        search_query = st.sidebar.text_input(
            "Enter Username",
            placeholder="e.g., elonmusk",
            help="Enter Twitter username without @ symbol",
        )
    else:
        search_query = st.sidebar.text_input(
            "Enter Keyword/Hashtag",
            placeholder="e.g., AI, climate change",
            help="Enter keyword or hashtag to search",
        )
    
    # Tweet limit with warning - default to 25
    tweet_limit = st.sidebar.slider(
        "Number of Tweets",
        min_value=10,
        max_value=25,  # Reduced max for free tier
        value=25,      # Default to 25
        step=5,
        help="⚠️ Free Twitter API tier is limited to 25 tweets per request"
    )
    
    # Add warning about free tier limits
    st.sidebar.warning("""
    ⚠️ **Free Tier Limits:**
    - 500 tweets per month
    - 25 tweets per request
    - 300 requests per 15 minutes
    
    **If you get rate-limited, reduce the size or wait a few minutes.**
    """)
    
    # Force refresh checkbox
    force_refresh = st.sidebar.checkbox("Force refresh (bypass cache)", value=False)
    
    # Debounce the fetch button
    if "last_fetch_ts" not in st.session_state:
        st.session_state.last_fetch_ts = 0.0
    
    # Search button with debouncing
    fetch = st.sidebar.button("🔍 Build Dashboard", type="primary")
    
    if fetch:
        now = time.time()
        if now - st.session_state.last_fetch_ts < 10:  # 10s guard
            st.info("Please wait a few seconds before fetching again.")
            st.stop()
        st.session_state.last_fetch_ts = now
        
        if search_query:
            # Initialize session state
            if "tweets_data" not in st.session_state:
                st.session_state.tweets_data = None
            
            # Fetch tweets with fixed function
            with st.spinner("Fetching tweets and analysing sentiment..."):
                try:
                    if search_type == "Keyword":
                        tweets_data = fetch_tweets_by_keyword_fixed(search_query, tweet_limit)
                    else:
                        # For username, use a simple fallback
                        st.warning("⚠️ Username search not yet optimized. Please use Keyword search.")
                        tweets_data = None
                    
                    if tweets_data is not None:
                        # Store in session state
                        st.session_state.tweets_data = tweets_data
                        st.session_state.search_params = {
                            "type": search_type,
                            "query": search_query,
                            "limit": tweet_limit,
                        }
                        
                        # Display success message
                        st.success(f"✅ Successfully analysed {len(tweets_data)} tweets!")
                        
                        # Show sample data
                        st.subheader("📊 Sample Data")
                        st.dataframe(tweets_data.head(10))
                        
                    else:
                        st.error("❌ Failed to fetch tweets. Please try again.")
                        
                except Exception as e:
                    st.error(f"❌ Unexpected error: {e}")
                    logger.error(f"Unexpected error in main: {e}")
        else:
            st.warning("⚠️ Please enter a search query")
    
    # Display results if data is available
    if st.session_state.get("tweets_data") is not None:
        tweets_data = st.session_state.tweets_data
        search_params = st.session_state.get("search_params", {})
        
        st.subheader(f"📈 Analysis Results for '{search_params.get('query', 'Unknown')}'")
        
        # Basic statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Tweets", len(tweets_data))
        
        with col2:
            avg_engagement = tweets_data.get("engagement", 0).mean() if "engagement" in tweets_data.columns else 0
            st.metric("Avg Engagement", f"{avg_engagement:.1f}")
        
        with col3:
            # If 'language' is missing, create it from 'lang'
            if isinstance(tweets_data, pd.DataFrame):
                if "language" not in tweets_data.columns and "lang" in tweets_data.columns:
                    tweets_data["language"] = tweets_data["lang"]

                # Safe series selection (handles missing column gracefully)
                lang_series = tweets_data["language"] if "language" in tweets_data.columns else pd.Series(dtype="object")

                # If empty (e.g., demo sample without lang), fall back to 'en'
                if lang_series.empty:
                    top_language = "en"
                    languages = pd.Series({"en": len(tweets_data)})
                else:
                    languages = lang_series.value_counts().head(1)
                    top_language = languages.index[0]
            else:
                # If tweets_data isn't a DataFrame for any reason, default
                languages = pd.Series({"en": 0})
                top_language = "en"
            
            st.metric("Most Common Language", top_language)
        
        with col4:
            if "created_at" in tweets_data.columns:
                latest_tweet = tweets_data["created_at"].max()
                st.metric("Latest Tweet", latest_tweet.strftime("%H:%M") if pd.notna(latest_tweet) else "N/A")
        
        # Show data table
        st.subheader("📋 Tweet Data")
        st.dataframe(tweets_data)


if __name__ == "__main__":
    main()
