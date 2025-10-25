"""
Real-Time Social Media Emotion & Sentiment Dashboard
Clean Streamlit implementation with CRAWL design spec
"""

import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List

# Import our clean services
from app.services.twitter import TwitterService
from app.services.cache import CacheService
from app.nlp.sentiment import SentimentPipeline
from app.nlp.emotion import EmotionPipeline
from app.data.normalize import normalize_tweets
from app.ui.theme import apply_theme
from app.ui.components import (
    create_metric_card, create_emotion_donut_chart, create_sentiment_bar_chart,
    create_emotion_trend_chart, create_tweet_card, create_empty_state,
    create_loading_state, create_status_badge
)

# Apply CRAWL theme
apply_theme()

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
            start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=1))
        with col2:
            end_date = st.date_input("End Date", value=datetime.now())
        
        # Language
        language = st.selectbox("Language", ["en", "es", "fr", "de", "it"], index=0)
        
        # Geography
        country = st.selectbox("Country", ["Any", "US", "UK", "CA", "AU", "DE", "FR"], index=0)
        
        # Tweet count
        tweet_count = st.slider("Number of Tweets", 10, 100, 25, 5)
        
        # Force refresh
        force_refresh = st.checkbox("Force refresh (bypass cache)", value=False)
        
        # Search button
        search_clicked = st.button("🔍 Build Dashboard", type="primary")
    
    # Main content
    if search_clicked and keyword:
        # Show loading state
        create_loading_state()
        
        # Fetch tweets
        tweets_data = twitter_service.search_tweets(
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            language=language,
            country=country if country != "Any" else None,
            max_tweets=tweet_count,
            force_refresh=force_refresh
        )
        
        if tweets_data and tweets_data.records:
            # Normalize data
            df = normalize_tweets(tweets_data.records)
            
            if not df.empty:
                # Analyze sentiment and emotion
                df = sentiment_pipeline.predict(df)
                df = emotion_pipeline.predict(df)
                
                # Cache results
                cache_service.store_results(keyword, df)
                
                # Display results
                display_results(df, keyword)
            else:
                create_status_badge("warning", "No valid tweets found after processing")
        else:
            create_status_badge("error", "No tweets found or API error")
    else:
        create_empty_state("Ready to analyze emotions and sentiment", "#AI")

def display_results(df: pd.DataFrame, keyword: str):
    """Display analysis results in tabs"""
    
    # Overview tab
    tab1, tab2, tab3 = st.tabs(["📊 Overview", "🗺️ Map", "📝 Tweets"])
    
    with tab1:
        st.subheader(f"Analysis Results for '{keyword}'")
        
        # KPI cards
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            create_metric_card("Total Tweets", str(len(df)))
        with col2:
            avg_engagement = df["engagement"].mean() if "engagement" in df.columns else 0
            create_metric_card("Avg Engagement", f"{avg_engagement:.1f}")
        with col3:
            top_lang = df["lang"].value_counts().index[0] if "lang" in df.columns else "en"
            create_metric_card("Most Common Language", top_lang)
        with col4:
            latest_time = df["created_at"].max() if "created_at" in df.columns else "N/A"
            latest_str = latest_time.strftime("%H:%M") if hasattr(latest_time, 'strftime') else "N/A"
            create_metric_card("Latest Tweet", latest_str)
        
        # Charts
        col1, col2 = st.columns(2)
        with col1:
            if "sentiment" in df.columns:
                sentiment_counts = df["sentiment"].value_counts().to_dict()
                fig_sentiment = create_sentiment_bar_chart(sentiment_counts)
                st.plotly_chart(fig_sentiment, use_container_width=True)
        
        with col2:
            if "emotion" in df.columns:
                emotion_counts = df["emotion"].value_counts().to_dict()
                fig_emotion = create_emotion_donut_chart(emotion_counts)
                st.plotly_chart(fig_emotion, use_container_width=True)
        
        # Trend chart
        if "created_at" in df.columns and "emotion" in df.columns:
            fig_trend = create_emotion_trend_chart(df)
            st.plotly_chart(fig_trend, use_container_width=True)
    
    with tab2:
        st.subheader("Geographic Distribution")
        if "country" in df.columns and not df["country"].isna().all():
            country_counts = df["country"].value_counts()
            st.bar_chart(country_counts)
        else:
            create_empty_state("No geographic data available", "Try searching for location-specific terms")
    
    with tab3:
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

if __name__ == "__main__":
    main()
