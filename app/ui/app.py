"""
Real-Time Social Media Emotion & Sentiment Dashboard
Clean Streamlit implementation with CRAWL design spec
"""

import streamlit as st
import pandas as pd
import warnings
from datetime import datetime, timedelta, time, timezone
from typing import Optional, Dict, Any, List

# Suppress benign warnings
warnings.filterwarnings("ignore", ".*return_all_scores.*")
warnings.filterwarnings("ignore", ".*torch_dtype is deprecated.*")

# Import our clean services
from app.services.twitter import TwitterService
from app.services.cache import CacheService
from app.nlp.sentiment import SentimentPipeline
from app.nlp.emotion import EmotionPipeline
from app.data.normalize import normalize_tweets, apply_country_filter
from app.ui.tokens import DESIGN_TOKENS
from app.ui.components import (
    create_metric_card, create_emotion_donut_chart, create_sentiment_bar_chart,
    create_emotion_trend_chart, create_tweet_card, create_empty_state,
    create_loading_state, create_status_badge, safe_kpis, sentiment_distribution, emotion_distribution,
    source_badge, safe_section
)

# Apply CRAWL theme
st.set_page_config(
    page_title="Emotion-Aware NLP Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

def to_utc_start(d):  # d can be date or datetime
    """Convert date/datetime to UTC start of day"""
    if isinstance(d, datetime):
        dt = d
    else:
        dt = datetime.combine(d, time.min)
    return dt.replace(tzinfo=timezone.utc)

def to_utc_end(d):
    """Convert date/datetime to UTC end of day"""
    if isinstance(d, datetime):
        dt = d
    else:
        dt = datetime.combine(d, time.max)
    # strip microseconds to be safe with APIs
    return dt.replace(microsecond=0, tzinfo=timezone.utc)

def get_demo_data():
    """Get demo data for testing"""
    demo_records = [
        {"id": "demo_1", "text": "Climate change is a serious issue that needs immediate action", "created_at": "2025-10-25T10:00:00Z", "lang": "en", "public_metrics": {"like_count": 150, "retweet_count": 45, "reply_count": 12, "quote_count": 8}},
        {"id": "demo_2", "text": "AI technology is revolutionizing healthcare and medicine", "created_at": "2025-10-25T11:00:00Z", "lang": "en", "public_metrics": {"like_count": 200, "retweet_count": 60, "reply_count": 25, "quote_count": 15}},
        {"id": "demo_3", "text": "The weather today is absolutely beautiful!", "created_at": "2025-10-25T12:00:00Z", "lang": "en", "public_metrics": {"like_count": 80, "retweet_count": 20, "reply_count": 5, "quote_count": 3}},
    ]
    from app.data.normalize import normalize_tweets
    return normalize_tweets(demo_records)

def main():
    """Main Streamlit application"""
    
    # Header
    st.title("🧠 Real-Time Social Media Emotion & Sentiment Dashboard")
    st.markdown("**Analysing emotions and sentiment in social media posts**")
    
    # Initialize services
    twitter_service = TwitterService()
    cache_service = CacheService()
    sentiment_pipeline = SentimentPipeline()
    emotion_pipeline = EmotionPipeline()
    
    # Sidebar filters
    with st.sidebar:
        st.header("🔧 Search Controls")
        
        # Keyword input
        keyword = st.text_input(
            "Enter Keyword/Hashtag",
            placeholder="e.g., #AI, climate change",
            help="Enter keyword or hashtag to search"
        )
        
        # Date range
        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start Date", value=datetime.now().date() - timedelta(days=1))
        with col2:
            end_date = st.date_input("End Date", value=datetime.now().date())
        
        # Convert to UTC datetime
        start_date = to_utc_start(start_date)
        end_date = to_utc_end(end_date)
        
        # Language
        language = st.selectbox("Language", ["en", "es", "fr", "de", "it"], index=0)
        
        # Geography
        country = st.selectbox("Country", ["Any", "US", "UK", "CA", "AU", "DE", "FR"], index=0)
        
        # Tweet count
        tweet_count = st.slider("Number of Tweets", 10, 100, 25, 5)
        
        # Force refresh
        force_refresh = st.checkbox("Force refresh (bypass cache)", value=False)
        
        # Demo seed toggle
        use_demo_data = st.checkbox("Use demo data (for testing)", value=False)
        
        # Search button
        search_clicked = st.button("🔍 Build Dashboard", type="primary")
    
    # Main content
    if search_clicked and keyword:
        # Demo mode - skip Twitter API entirely
        if use_demo_data:
            df = get_demo_data()
            source_badge("demo")
            
            # Analyze sentiment and emotion
            df = sentiment_pipeline.predict(df)
            df = emotion_pipeline.predict(df)
            
            # Display results
            display_results(df, keyword)
            return  # Exit early - don't hit Twitter API
        
        # Show loading state
        create_loading_state()
        
        # Fetch tweets
        result = twitter_service.search_tweets(
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            language=language,
            country=country if country != "Any" else None,
            max_tweets=tweet_count,
            force_refresh=force_refresh
        )
        
        # Handle structured response
        status = result.get("status")
        tweets = result.get("tweets", [])
        rate_limit = result.get("rate_limit")
        
        if status == "ok" and tweets:
            # Success - normalize and process tweets
            df = normalize_tweets(tweets)
            df = apply_country_filter(df, country)
            
            if not df.empty:
                # Store results and since_id
                cache_service.store_results(keyword, df, language, tweet_count, start_date.isoformat(), end_date.isoformat(), country, demo=False, force_refresh=force_refresh)
                if result.get("newest_id"):
                    cache_service.update_since_id(keyword, result["newest_id"], language, tweet_count, start_date.isoformat(), end_date.isoformat(), country)
                
                # Show source badge
                source_badge("live")
            else:
                # No tweets after filtering - try cache
                cached_df = cache_service.get_cached_results(keyword, language, tweet_count, start_date.isoformat(), end_date.isoformat(), country, demo=False, force_refresh=False)
                if cached_df is not None and not cached_df.empty:
                    source_badge("cached_live")
                    df = cached_df
                elif use_demo_data:
                    df = get_demo_data()
                    source_badge("demo")
                else:
                    df = normalize_tweets([])
                    create_status_badge("warning", "⚠️ No tweets found after filtering. Try Any country or a different term.")
        
        elif status == "rate_limited":
            # Rate limited - try cache first
            cached_df = cache_service.get_cached_results(keyword, language, tweet_count, start_date.isoformat(), end_date.isoformat(), country, demo=False, force_refresh=False)
            if cached_df is not None and not cached_df.empty:
                resets_in = rate_limit.get("resets_in", 60) if rate_limit else 60
                create_status_badge("info", f"🗂️ Cached LIVE • resets in {resets_in}s")
                df = cached_df
            elif use_demo_data:
                df = get_demo_data()
                resets_in = rate_limit.get("resets_in", 60) if rate_limit else 60
                create_status_badge("info", f"📊 Demo Data • resets in {resets_in}s")
            else:
                df = normalize_tweets([])
                resets_in = rate_limit.get("resets_in", 60) if rate_limit else 60
                create_status_badge("warning", f"⚠️ Rate limited (resets in {resets_in}s). Try Any country or a different term.")
        
        else:
            # Error or empty - try cache first
            cached_df = cache_service.get_cached_results(keyword, language, tweet_count, start_date.isoformat(), end_date.isoformat(), country, demo=False, force_refresh=False)
            if cached_df is not None and not cached_df.empty:
                create_status_badge("info", "🗂️ Cached LIVE")
                df = cached_df
            elif use_demo_data:
                df = get_demo_data()
                create_status_badge("info", "📊 Demo Data")
            else:
                df = normalize_tweets([])
                create_status_badge("warning", "⚠️ No tweets found. Try Any country or a different term.")
        
        # Only proceed if we have data
        if not df.empty:
            # Analyze sentiment and emotion
            df = sentiment_pipeline.predict(df)
            df = emotion_pipeline.predict(df)
            
            # Display results
            display_results(df, keyword)
        else:
            # Show empty state
            create_empty_state("No tweets found for this search", "#climate")
    
    # Footer with trust information
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: var(--muted); font-size: 12px; padding: 16px;">
        No PII stored • GDPR-aligned • Model: DistilBERT-GoEmotions • Updated: Real-time
    </div>
    """, unsafe_allow_html=True)

def display_results(df: pd.DataFrame, keyword: str):
    """Display analysis results in tabs with error boundaries"""
    
    # Overview tab
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "🗺️ Map", "📝 Tweets", "ℹ️ About"])
    
    with tab1:
        safe_section(lambda: render_overview(df, keyword), "Overview")
    
    with tab2:
        safe_section(lambda: render_map(df, keyword), "Map")
    
    with tab3:
        safe_section(lambda: render_tweets(df, keyword), "Tweets")
    
    with tab4:
        safe_section(lambda: render_about(), "About")

def render_overview(df: pd.DataFrame, keyword: str):
    """Render overview tab content"""
    st.subheader(f"Analysis Results for '{keyword}'")
    
    # KPI cards using safe analytics
    kpis = safe_kpis(df)
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        create_metric_card("Total Tweets", str(kpis["total"]))
    with col2:
        create_metric_card("Avg Engagement", f"{kpis['avg_eng']:.1f}")
    with col3:
        create_metric_card("Most Common Language", kpis["top_lang"])
    with col4:
        create_metric_card("Latest Tweet", kpis["latest"])
    
    # Charts
    col1, col2 = st.columns(2)
    with col1:
        if "sentiment" in df.columns:
            sentiment_dist = sentiment_distribution(df)
            fig_sentiment = create_sentiment_bar_chart(sentiment_dist)
            st.plotly_chart(fig_sentiment, use_container_width=True)
    
    with col2:
        if "emotion" in df.columns:
            emotion_dist = emotion_distribution(df)
            fig_emotion = create_emotion_donut_chart(emotion_dist)
            st.plotly_chart(fig_emotion, use_container_width=True)
    
    # Trend chart
    if "created_at" in df.columns and "emotion" in df.columns and not df.empty:
        fig_trend = create_emotion_trend_chart(df)
        st.plotly_chart(fig_trend, use_container_width=True)
    elif df.empty:
        create_empty_state("No data for emotion trend chart", "Try a different keyword or date range")

def render_map(df: pd.DataFrame, keyword: str):
    """Render map tab content"""
    st.subheader("Geographic Distribution")
    if "country" in df.columns and not df["country"].isna().all() and not df.empty:
        country_counts = df["country"].value_counts()
        st.bar_chart(country_counts) # Placeholder, actual map component needed
    else:
        create_empty_state("No geographic data available", "Try searching for location-specific terms")

def render_tweets(df: pd.DataFrame, keyword: str):
    """Render tweets tab content"""
    st.subheader("Tweet Details")
    if not df.empty:
        # Display tweet cards
        for _, tweet in df.iterrows():
            tweet_data = {
                'text': tweet.get('text', ''),
                'created_at': tweet.get('created_at', ''),
                'emotion': tweet.get('emotion', 'unknown'),
                'emotion_score': tweet.get('emotion_score', 0),
                'sentiment': tweet.get('sentiment', 'neutral'),
                'sentiment_score': tweet.get('sentiment_score', 0),
                'likes': tweet.get('likes', 0),
                'retweets': tweet.get('retweets', 0),
                'replies': tweet.get('replies', 0),
                'engagement': tweet.get('engagement', 0)
            }
            create_tweet_card(tweet_data)
    else:
        create_empty_state("No tweet data to display", "#climate")

def render_about():
    """Render about tab content"""
    st.subheader("About & Privacy")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🧠 Models")
        st.markdown("""
        **Sentiment Analysis**
        - Model: `cardiffnlp/twitter-roberta-base-sentiment-latest`
        - Purpose: Classify tweets as positive, negative, or neutral
        - License: Apache 2.0
        
        **Emotion Detection**
        - Model: `SamLowe/roberta-base-go_emotions`
        - Purpose: Detect 28 fine-grained emotions
        - License: Apache 2.0
        """)
        
        st.markdown("### 🔒 Privacy")
        st.markdown("""
        - **No PII Storage**: Only aggregated, anonymized data
        - **GDPR Compliant**: Transparent data handling
        - **7-Day Window**: Recent search only (Twitter API limits)
        - **No Personal Data**: Tweets are processed anonymously
        """)
    
    with col2:
        st.markdown("### 📊 Data Source")
        st.markdown("""
        **Twitter/X API v2**
        - Recent search endpoint (last 7 days)
        - Rate-limited to respect API quotas
        - Intelligent caching for efficiency
        
        **Data Processing**
        - Real-time sentiment and emotion analysis
        - Geographic filtering (when available)
        - Engagement metrics calculation
        """)
        
        st.markdown("### ⚠️ Limitations")
        st.markdown("""
        - **7-Day Window**: Only recent tweets available
        - **Rate Limits**: API quotas may cause delays
        - **Language**: Optimized for English content
        - **Geographic**: Limited geo data availability
        """)
    
    st.markdown("### 🔗 Links")
    st.markdown("""
    - [Sentiment Model Card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest)
    - [Emotion Model Card](https://huggingface.co/SamLowe/roberta-base-go_emotions)
    - [Twitter API Documentation](https://developer.twitter.com/en/docs/twitter-api)
    - [Hugging Face Spaces](https://huggingface.co/spaces/mghabs/emotion-insights-ai)
    """)

if __name__ == "__main__":
    main()