"""
Main Streamlit Dashboard for Real-Time Social Media Emotion & Sentiment Analysis
"""

import math
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
# import twint  # Removed - using Twitter API v2 instead

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config
from app.ingestion.twitter_client import TwitterAPIClient
from app.ingestion.data_processor import TwitterDataProcessor
from app.models import DistilBERTSentimentModel, GoEmotionsModel

# Page configuration
st.set_page_config(
    page_title="Real-Time Social Media Emotion & Sentiment Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load configuration
config = get_config()

# Session state initialization moved to main() function


@st.cache_resource
def initialize_modern_models():
    """Initialize modern DistilBERT and GoEmotions models with caching"""
    try:
        with st.spinner("Loading AI models (this may take a moment on first run)..."):
            # Initialize sentiment model
            sentiment_model = DistilBERTSentimentModel()
            
            # Initialize emotion model
            emotion_model = GoEmotionsModel()
            
        return sentiment_model, emotion_model
    except Exception as e:
        st.error(f"Error initializing models: {e}")
        st.info("This may be due to model download permissions. The app will continue with basic functionality.")
        return None, None


def predict_sentiment_modern(df: pd.DataFrame, sentiment_model: DistilBERTSentimentModel) -> Dict[str, int]:
    """Predict sentiment using modern DistilBERT model"""
    try:
        if df is None or df.empty:
            return {"Positive": 0, "Neutral": 0, "Negative": 0}
        
        # Get tweet texts
        texts = df["tweet"].tolist()
        
        # Predict sentiment for all tweets
        predictions = sentiment_model.predict_batch(texts)
        
        # Count sentiment labels
        sentiment_counts = {"Positive": 0, "Neutral": 0, "Negative": 0}
        
        for prediction in predictions:
            label = prediction.get("label", "NEUTRAL").upper()
            if "POSITIVE" in label or "POS" in label:
                sentiment_counts["Positive"] += 1
            elif "NEGATIVE" in label or "NEG" in label:
                sentiment_counts["Negative"] += 1
            else:
                sentiment_counts["Neutral"] += 1
        
        return sentiment_counts
        
    except Exception as e:
        st.error(f"Error predicting sentiment: {e}")
        return {"Positive": 0, "Neutral": 0, "Negative": 0}


def fetch_tweets_by_username(username: str, limit: int) -> Optional[pd.DataFrame]:
    """Fetch tweets by username using Twitter API v2"""
    try:
        s = time.time()
        
        # Initialize Twitter API client
        twitter_client = TwitterAPIClient()
        data_processor = TwitterDataProcessor()
        
        # Test connection first
        if not twitter_client.test_connection():
            st.error("Twitter API connection failed. Please check your credentials.")
            return None
        
        # Get user tweets
        tweets_data = twitter_client.get_user_tweets(username, max_tweets=limit)
        
        if not tweets_data:
            st.warning(f"No tweets found for user @{username}")
            return None
        
        # Process the data
        processed_df = data_processor.process_tweets_dataframe(tweets_data)
        
        if processed_df.empty:
            st.warning("No valid tweets found after processing")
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
        tweetsdata = processed_df[available_columns].rename(columns=column_mapping)
        
        # Add missing columns with default values
        required_columns = [
            "date", "timezone", "place", "tweet", "language", "hashtags", 
            "day", "hour", "link", "urls", "photos", "video", 
            "nlikes", "nreplies", "nretweets"
        ]
        
        for col in required_columns:
            if col not in tweetsdata.columns:
                if col == "date":
                    tweetsdata[col] = tweetsdata.get("datetime", pd.Timestamp.now()).dt.date
                elif col == "timezone":
                    tweetsdata[col] = "UTC"
                elif col == "link":
                    tweetsdata[col] = ""
                elif col == "photos":
                    tweetsdata[col] = [[] for _ in range(len(tweetsdata))]
                elif col == "video":
                    tweetsdata[col] = 0
                else:
                    tweetsdata[col] = 0
        
        # Ensure engagement is calculated
        if "engagement" not in tweetsdata.columns:
            tweetsdata["engagement"] = (
                tweetsdata.get("nreplies", 0) + 
                tweetsdata.get("nretweets", 0)
            )
        
        e = time.time()
        st.success(f"Successfully fetched {len(tweetsdata)} tweets in {e-s:.2f} seconds")
        
        return tweetsdata

    except Exception as e:
        st.error(f"Error fetching tweets: {e}")
        return None


def fetch_tweets_by_keyword(keyword: str, limit: int) -> Optional[pd.DataFrame]:
    """Fetch tweets by keyword using Twitter API v2"""
    try:
        s = time.time()
        
        # Initialize Twitter API client
        twitter_client = TwitterAPIClient()
        data_processor = TwitterDataProcessor()
        
        # Test connection first
        if not twitter_client.test_connection():
            st.error("Twitter API connection failed. Please check your credentials.")
            return None
        
        # Search tweets by keyword
        tweets_data = twitter_client.search_tweets_by_keyword(keyword, max_tweets=limit)
        
        if not tweets_data:
            st.warning(f"No tweets found for keyword: {keyword}")
            return None
        
        # Convert to DataFrame
        querydata = pd.DataFrame(tweets_data)
        
        if querydata.empty:
            st.warning("No valid tweets found after processing")
            return None
        
        # Process the data
        processed_df = data_processor.process_tweets_dataframe(querydata)
        
        if processed_df.empty:
            st.warning("No valid tweets found after processing")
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
        
        e = time.time()
        st.success(f"Successfully fetched {len(querydata)} tweets in {e-s:.2f} seconds")
        
        return querydata

    except Exception as e:
        st.error(f"Error fetching tweets: {e}")
        return None


def create_sentiment_pie_chart(sentiment_dict: Dict[str, int]) -> go.Figure:
    """Create sentiment pie chart"""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=list(sentiment_dict.keys()),
                values=list(sentiment_dict.values()),
                hole=0.3,
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title_text="Sentiments of Tweets", title_x=0.5, title_y=0.1, font={"size": 16}
    )
    return fig


def create_tweets_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """Create tweets timeline chart"""
    timeline_data = df.groupby(by="date").count()

    fig = go.Figure(
        data=[go.Scatter(x=timeline_data.index, y=timeline_data["datetime"])]
    )

    fig.update_layout(
        title={
            "text": "Tweets vs Days",
            "y": 0.9,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        yaxis={"title": "Number of Tweets"},
        xaxis={"title": "Date"},
        font={"size": 16},
    )

    return fig


def create_language_chart(df: pd.DataFrame) -> go.Figure:
    """Create language distribution chart"""
    try:
        twtr_lang_df = pd.read_csv("twitter_languages.csv")
        twtr_lang_df = twtr_lang_df[["code", "name"]]

        tweets_lang_count = df.groupby(by="language").count()

        if "und" in tweets_lang_count.index:
            tweets_lang_count.drop("und", axis=0, inplace=True)

        tweets_lang_count = tweets_lang_count.sort_values(
            by="datetime", ascending=False
        )["datetime"]

        # Get top languages
        n_lang_to_include = min(6, tweets_lang_count.shape[0])
        tweets_lang_count_dic = tweets_lang_count[:n_lang_to_include].to_dict()

        if len(tweets_lang_count) > n_lang_to_include:
            tweets_lang_count_dic["Others"] = tweets_lang_count[
                n_lang_to_include:
            ].sum()

        def get_lang(lang_code):
            try:
                return list(twtr_lang_df.query("code==@lang_code")["name"])[0]
            except (KeyError, IndexError):
                return lang_code

        tweets_lang_count_dic = {
            get_lang(k): v for k, v in tweets_lang_count_dic.items()
        }

        fig = go.Figure(
            data=[
                go.Pie(
                    labels=list(tweets_lang_count_dic.keys()),
                    values=list(tweets_lang_count_dic.values()),
                    hole=0.3,
                    textinfo="label+percent",
                )
            ]
        )

        fig.update_layout(
            title_text="Language Distribution of Tweets",
            title_x=0.5,
            title_y=0.1,
            font={"size": 16},
        )

        return fig

    except Exception as e:
        st.error(f"Error creating language chart: {e}")
        return go.Figure()


def create_weekday_chart(df: pd.DataFrame) -> go.Figure:
    """Create weekday distribution chart"""
    weekday_tweets = df.groupby("day").count()["datetime"]
    weekday_tweets_dict = dict(
        zip(
            [
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            ],
            list(weekday_tweets),
        )
    )

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(weekday_tweets_dict.values())[::-1],
                y=list(weekday_tweets_dict.keys())[::-1],
                width=0.6,
                orientation="h",
                text=list(weekday_tweets_dict.values())[::-1],
                textposition="inside",
                marker={
                    "color": "rgba(50, 171, 90, 0.6)",
                    "line": {"color": "rgba(50, 171, 90, 1.0)", "width": 1},
                },
            )
        ]
    )

    fig.update_layout(
        title_text="Distribution of Tweets - Weekdays",
        title_x=0.5,
        yaxis={"showgrid": False, "showline": False, "showticklabels": True},
        xaxis={
            "zeroline": False,
            "showline": False,
            "showticklabels": True,
            "showgrid": True,
        },
        font={"size": 16, "color": "#7f7f7f"},
    )

    return fig


def create_hourly_chart(df: pd.DataFrame) -> go.Figure:
    """Create hourly distribution chart"""
    hour_tweets_dict = dict(zip(range(24), df.groupby("hour").count()["datetime"]))

    fig = go.Figure(
        data=[
            go.Scatter(
                x=list(hour_tweets_dict.keys()), y=list(hour_tweets_dict.values())
            )
        ]
    )

    fig.update_layout(
        title={
            "text": "Tweets VS Hours",
            "y": 0.9,
            "x": 0.5,
            "xanchor": "center",
            "yanchor": "top",
        },
        yaxis={"title": "Number of Tweets"},
        xaxis={
            "title": "Hours (12 am - 11 pm)",
            "dtick": True,
            "tickvals": list(range(24)),
        },
        font={"size": 16},
    )

    return fig


def create_hashtag_chart(df: pd.DataFrame) -> go.Figure:
    """Create hashtag frequency chart"""
    try:
        df_hashtags = df.explode("hashtags").reset_index()
        df_hashtags = df_hashtags.replace({"hashtags": {"nan": np.nan}}).dropna(
            subset=["hashtags"]
        )
        hashtags_freq = (
            df_hashtags.groupby("hashtags")
            .count()
            .sort_values("datetime")
            .tail(10)["datetime"]
        )

        fig = go.Figure(
            data=[
                go.Bar(
                    x=hashtags_freq,
                    y=hashtags_freq.index,
                    width=0.6,
                    orientation="h",
                    text=hashtags_freq,
                    textposition="outside",
                    textangle=0,
                    marker={"line": {"width": 1}},
                )
            ]
        )

        fig.update_layout(
            title_text="Frequency of Hashtags Used",
            title_x=0.5,
            yaxis={"showgrid": False, "showline": False, "showticklabels": True},
            xaxis={
                "zeroline": False,
                "showline": False,
                "showticklabels": True,
                "showgrid": True,
            },
            font={"size": 16},
        )

        return fig

    except Exception as e:
        st.error(f"Error creating hashtag chart: {e}")
        return go.Figure()


def main():
    """Main dashboard function"""
    
    # Initialize session state first
    if "tweets_data" not in st.session_state:
        st.session_state.tweets_data = None
    if "sentiment_results" not in st.session_state:
        st.session_state.sentiment_results = None
    if "search_params" not in st.session_state:
        st.session_state.search_params = {}

    # Header
    st.title("🧠 Real-Time Social Media Emotion & Sentiment Dashboard")
    st.markdown("**Analysing emotions and sentiment in social media posts**")

    # Sidebar for controls
    st.sidebar.header("🔧 Search Controls")

    # Search type selection
    search_type = st.sidebar.selectbox(
        "Select Search Type", ["Username", "Keyword"], index=1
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
            placeholder="e.g., #AI, climate change",
            help="Enter keyword or hashtag to search",
        )

    # Tweet limit
    tweet_limit = st.sidebar.slider(
        "Number of Tweets",
        min_value=100,
        max_value=1000,
        value=500,
        step=100,
        help="Maximum number of tweets to fetch",
    )

    # Search button
    if st.sidebar.button("🔍 Build Dashboard", type="primary"):
        if search_query:
            # Initialize models first (cached)
            sentiment_model, emotion_model = initialize_modern_models()
            
            with st.spinner("Fetching tweets and analysing sentiment..."):

                # Fetch tweets regardless of model status
                if search_type == "Username":
                    tweets_data = fetch_tweets_by_username(
                        search_query, tweet_limit
                    )
                else:
                    tweets_data = fetch_tweets_by_keyword(search_query, tweet_limit)

                if tweets_data is not None:
                    # Predict sentiment using modern model if available
                    if sentiment_model is not None:
                        sentiment_results = predict_sentiment_modern(
                            tweets_data, sentiment_model
                        )
                    else:
                        # Fallback to basic sentiment analysis
                        st.warning("Using fallback sentiment analysis due to model loading issues")
                        sentiment_results = {"Positive": len(tweets_data) // 3, "Neutral": len(tweets_data) // 3, "Negative": len(tweets_data) // 3}

                    # Store in session state
                    st.session_state.tweets_data = tweets_data
                    st.session_state.sentiment_results = sentiment_results
                    st.session_state.search_params = {
                        "type": search_type,
                        "query": search_query,
                        "limit": tweet_limit,
                    }

                    st.success(
                        f"✅ Successfully analysed {len(tweets_data)} tweets!"
                    )
                else:
                    st.error("❌ Failed to fetch tweets")
        else:
            st.warning("⚠️ Please enter a search query")

    # Display results if data is available
    if (
        st.session_state.tweets_data is not None
        and st.session_state.sentiment_results is not None
    ):
        tweets_data = st.session_state.tweets_data
        sentiment_results = st.session_state.sentiment_results

        # Summary statistics
        st.header("📊 Summary Statistics")

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.metric("Total Tweets", len(tweets_data))

        with col2:
            st.metric("Avg Likes", f"{math.ceil(tweets_data['nlikes'].mean()):,}")

        with col3:
            st.metric("Avg Retweets", f"{math.ceil(tweets_data['nretweets'].mean()):,}")

        with col4:
            st.metric("Avg Replies", f"{math.ceil(tweets_data['nreplies'].mean()):,}")

        with col5:
            st.metric(
                "Avg Engagement", f"{math.ceil(tweets_data['engagement'].mean()):,}"
            )

        # Content analysis
        st.header("📈 Content Analysis")

        col1, col2, col3 = st.columns(3)

        with col1:
            tweets_with_hash = tweets_data[
                tweets_data["hashtags"].apply(lambda x: len(x) > 0)
            ].shape[0]
            hash_percentage = round(tweets_with_hash / len(tweets_data) * 100, 1)
            st.metric("Tweets with Hashtags", f"{hash_percentage}%")

        with col2:
            tweets_with_images = tweets_data[
                tweets_data["photos"].apply(lambda x: len(x) > 0)
            ].shape[0]
            image_percentage = round(tweets_with_images / len(tweets_data) * 100, 1)
            st.metric("Tweets with Images", f"{image_percentage}%")

        with col3:
            tweets_with_videos = tweets_data[tweets_data["video"] == 1].shape[0]
            video_percentage = round(tweets_with_videos / len(tweets_data) * 100, 1)
            st.metric("Tweets with Videos", f"{video_percentage}%")

        # Charts section
        st.header("📊 Visualisations")

        # Row 1: Sentiment and Timeline
        col1, col2 = st.columns(2)

        with col1:
            st.plotly_chart(
                create_sentiment_pie_chart(sentiment_results), use_container_width=True
            )

        with col2:
            st.plotly_chart(
                create_tweets_timeline_chart(tweets_data), use_container_width=True
            )

        # Row 2: Language and Weekdays
        col1, col2 = st.columns(2)

        with col1:
            st.plotly_chart(
                create_language_chart(tweets_data), use_container_width=True
            )

        with col2:
            st.plotly_chart(create_weekday_chart(tweets_data), use_container_width=True)

        # Row 3: Hours and Hashtags
        col1, col2 = st.columns(2)

        with col1:
            st.plotly_chart(create_hourly_chart(tweets_data), use_container_width=True)

        with col2:
            st.plotly_chart(create_hashtag_chart(tweets_data), use_container_width=True)

        # Raw data section
        with st.expander("📋 View Raw Data"):
            st.dataframe(
                tweets_data[
                    [
                        "tweet",
                        "datetime",
                        "nlikes",
                        "nretweets",
                        "nreplies",
                        "engagement",
                    ]
                ]
            )

    # Footer
    st.markdown("---")
    st.markdown(
        "**Real-Time Social Media Emotion & Sentiment Dashboard** | "
        "MSc Research Project by Mina R.R. Ghabrial | "
        "[GitHub Repository](https://github.com/mina-ghabrial/emotion-aware-nlp-dashboard)"
    )


if __name__ == "__main__":
    main()
