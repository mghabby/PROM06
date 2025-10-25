"""
Optimized dashboard with proper error handling, diagnostics, and termination logic
"""

import streamlit as st
import pandas as pd
import time
from typing import Optional, Dict, Any, List
import logging

# Import the optimized client
from app.ingestion.twitter_client_optimized import OptimizedTwitterAPIClient
from app.ingestion.data_processor import TwitterDataProcessor

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def search_recent_tweets_optimized(keyword: str, target: int = 25) -> List[Dict[str, Any]]:
    """
    Optimized search function with proper termination and diagnostics
    """
    try:
        # Initialize optimized Twitter API client
        twitter_client = OptimizedTwitterAPIClient()
        
        # Search tweets by keyword with proper termination
        tweets_data = twitter_client.search_tweets_by_keyword_optimized(
            keyword, max_tweets=target
        )
        
        return tweets_data or []
        
    except Exception as e:
        logger.error(f"Error in search_recent_tweets_optimized: {e}")
        raise RuntimeError(f"Search failed: {e}")


def fetch_tweets_by_keyword_fixed(keyword: str, limit: int) -> Optional[pd.DataFrame]:
    """
    Fixed fetch tweets by keyword with timeout, progress indicators, and diagnostics
    """
    try:
        s = time.time()
        
        # Initialize data processor
        data_processor = TwitterDataProcessor()
        
        # Test connection first
        st.info("🔍 Testing Twitter API connection...")
        twitter_client = OptimizedTwitterAPIClient()
        if not twitter_client.test_connection():
            st.error("❌ Twitter API connection failed. Please check your credentials.")
            return None
        
        st.success("✅ Twitter API connection successful!")
        
        # Search tweets with progress indicator and diagnostics
        st.info(f"🔍 Searching for tweets containing '{keyword}'...")
        
        # Use progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Update progress
        progress_bar.progress(25)
        status_text.text("📡 Making API request...")
        
        # Search tweets by keyword with reduced limit
        actual_limit = min(limit, 25)  # Cap at 25 for free tier
        
        try:
            # Make the search call
            raw_tweets = search_recent_tweets_optimized(keyword, target=actual_limit)
            
            progress_bar.progress(50)
            status_text.text("📊 Processing tweet data...")
            
        except RuntimeError as err:
            st.error(f"❌ Search failed: {str(err)}")
            raw_tweets = []
        
        if not raw_tweets:
            st.warning("⚠️ No tweets returned (rate limit, strict query, or timeout). Try fewer tweets or another term.")
            return None
        
        # Convert to DataFrame
        querydata = pd.DataFrame(raw_tweets)
        
        if querydata.empty:
            st.warning("⚠️ No valid tweets found after processing")
            return None
        
        progress_bar.progress(75)
        status_text.text("🔄 Finalizing data...")
        
        # Process the data
        processed_df = data_processor.process_tweets_dataframe(querydata)
        
        if processed_df.empty:
            st.warning("⚠️ No valid tweets found after processing")
            return None
        
        # Rename columns to match expected format
        column_mapping = {
            'text': 'tweet',
            'lang': 'language',
            'created_at': 'datetime',
            'nlikes': 'nlikes',
            'nretweets': 'nretweets', 
            'nreplies': 'nreplies',
            'engagement': 'engagement',
            'hashtags': 'hashtags',
            'urls': 'urls',
            'place': 'place',
            'day': 'day',
            'hour': 'hour'
        }
        
        # Select and rename columns
        available_columns = [col for col in column_mapping.keys() if col in processed_df.columns]
        querydata = processed_df[available_columns].rename(columns=column_mapping)
        
        # Add missing columns with default values
        required_columns = [
            "date", "timezone", "place", "tweet", "language", "hashtags", 
            "day", "hour", "link", "urls", "photos", "video", 
            "nlikes", "nreplies", "nretweets"
        ]
        
        for col in required_columns:
            if col not in querydata.columns:
                if col == "date":
                    querydata[col] = querydata.get("datetime", pd.Timestamp.now()).dt.date
                elif col == "timezone":
                    querydata[col] = "UTC"
                elif col == "link":
                    querydata[col] = ""
                elif col == "photos":
                    querydata[col] = [[] for _ in range(len(querydata))]
                elif col == "video":
                    querydata[col] = 0
                else:
                    querydata[col] = 0
        
        # Ensure engagement is calculated
        if "engagement" not in querydata.columns:
            querydata["engagement"] = (
                querydata.get("nreplies", 0) + 
                querydata.get("nretweets", 0)
            )
        
        progress_bar.progress(100)
        status_text.text("✅ Complete!")
        
        e = time.time()
        st.success(f"🎉 Successfully fetched {len(querydata)} tweets in {e-s:.2f} seconds")
        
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
    Main dashboard function with proper error handling and diagnostics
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
    """)
    
    # Search button
    if st.sidebar.button("🔍 Build Dashboard", type="primary"):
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
            languages = tweets_data.get("language", "en").value_counts().head(1)
            most_common_lang = languages.index[0] if not languages.empty else "en"
            st.metric("Most Common Language", most_common_lang)
        
        with col4:
            if "datetime" in tweets_data.columns:
                latest_tweet = tweets_data["datetime"].max()
                st.metric("Latest Tweet", latest_tweet.strftime("%H:%M") if pd.notna(latest_tweet) else "N/A")
        
        # Show data table
        st.subheader("📋 Tweet Data")
        st.dataframe(tweets_data)


if __name__ == "__main__":
    main()
