"""
Enhanced Streamlit Dashboard with Advanced Filtering
"""

import pickle
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.ingestion import TwitterAPIClient, TwitterDataProcessor
from app.preprocessing import RealTimeFilterPipeline
from config.settings import get_config, validate_config

from .components import (
    create_error_message,
    create_footer,
    create_header,
    create_search_controls,
    create_sidebar_header,
    create_success_message,
    create_warning_message,
)
from .filter_components import (
    create_advanced_filters_sidebar,
    create_date_range_visualization,
    create_filter_preview,
    create_filter_statistics_dashboard,
    create_filter_summary,
    create_geographic_visualization,
    create_language_distribution,
)
from .tabs import (
    about_ethics_tab,
    map_tab,
    model_insights_tab,
    overview_tab,
    tweet_feed_tab,
)

# Page configuration
st.set_page_config(
    page_title="Real-Time Social Media Emotion & Sentiment Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Load configuration
config = get_config()

# Initialize session state
if "tweets_data" not in st.session_state:
    st.session_state.tweets_data = None
if "sentiment_results" not in st.session_state:
    st.session_state.sentiment_results = None
if "search_params" not in st.session_state:
    st.session_state.search_params = {}
if "twitter_client" not in st.session_state:
    st.session_state.twitter_client = None
if "data_processor" not in st.session_state:
    st.session_state.data_processor = None
if "filter_pipeline" not in st.session_state:
    st.session_state.filter_pipeline = None
if "filtered_data" not in st.session_state:
    st.session_state.filtered_data = None


def initialize_services():
    """Initialize Twitter API client and data processor"""
    if st.session_state.twitter_client is None:
        st.session_state.twitter_client = TwitterAPIClient()
    if st.session_state.data_processor is None:
        st.session_state.data_processor = TwitterDataProcessor()
    if st.session_state.filter_pipeline is None:
        st.session_state.filter_pipeline = RealTimeFilterPipeline()


def load_legacy_models():
    """Load the existing TF-IDF and K-means models"""
    try:
        stopwords_model = pickle.load(open("stopwords.pkl", "rb"))
        stemmer_model = pickle.load(open("stemmer.pkl", "rb"))
        vectorizer = pickle.load(open("final_vectorizer.pkl", "rb"))
        kmeans = pickle.load(open("final_kmeans.pkl", "rb"))
        return stopwords_model, stemmer_model, vectorizer, kmeans
    except FileNotFoundError as e:
        create_error_message(f"Model files not found: {e}")
        return None, None, None, None


def sentiment_predict(df, stopwords_model, stemmer_model, vectorizer, kmeans):
    """Predict sentiment using the existing TF-IDF + K-means model"""

    def cleaning(tweet, remove_stopwords=True):
        text = re.sub("[^a-zA-Z]", " ", tweet)
        words = text.lower().split()

        if remove_stopwords:
            stops = set(stopwords_model)
            words = [w for w in words if w not in stops]

        b = []
        stemmer = stemmer_model
        for word in words:
            b.append(stemmer.stem(word))

        return b

    clean_text = []
    for review in df["text"]:
        clean_text.append(" ".join(cleaning(review)))

    transformed_text = vectorizer.transform(clean_text)
    clusters = kmeans.predict(transformed_text)
    unique, frequency = np.unique(clusters, return_counts=True)

    output_dic = {"Positive": 0, "Neutral": 0, "Negative": 0}

    # Map clusters to sentiment labels (this might need adjustment based on your model)
    if len(frequency) >= 3:
        output_dic["Positive"] = frequency[1] if len(frequency) > 1 else 0
        output_dic["Neutral"] = frequency[0] if len(frequency) > 0 else 0
        output_dic["Negative"] = frequency[2] if len(frequency) > 2 else 0

    return output_dic


def apply_filters_to_data(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    """Apply filters to the data"""
    if df is None or df.empty:
        return df

    try:
        # Convert dates to datetime objects
        start_date = (
            datetime.combine(filters["start_date"], datetime.min.time())
            if filters["start_date"]
            else None
        )
        end_date = (
            datetime.combine(filters["end_date"], datetime.max.time())
            if filters["end_date"]
            else None
        )

        # Apply filters using the pipeline
        filtered_df = st.session_state.filter_pipeline.apply_filters(
            df,
            region=filters["region"],
            start_date=start_date,
            end_date=end_date,
            preset_date=filters["preset_date"],
            languages=filters["languages"],
            min_engagement=filters["min_engagement"],
            min_length=filters["min_length"],
            max_length=filters["max_length"],
        )

        return filtered_df

    except Exception as e:
        create_error_message(f"Error applying filters: {e}")
        return df


def main():
    """Main dashboard function"""

    # Initialize services
    initialize_services()

    # Header
    create_header(
        "Real-Time Social Media Emotion & Sentiment Dashboard",
        "Analysing emotions and sentiment in social media posts with advanced filtering",
    )

    # Sidebar for controls
    create_sidebar_header()

    # API Status Check
    with st.sidebar.expander("🔧 API Status"):
        if st.button("Test Twitter API Connection"):
            with st.spinner("Testing connection..."):
                if st.session_state.twitter_client.test_connection():
                    create_success_message("Twitter API connection successful!")
                else:
                    create_error_message(
                        "Twitter API connection failed. Check your credentials."
                    )

    # Basic search controls
    search_type, search_query, tweet_limit = create_search_controls()

    # Advanced filters
    filters = create_advanced_filters_sidebar()

    # Search button
    if st.sidebar.button("🔍 Build Dashboard", type="primary"):
        if search_query:
            with st.spinner("Fetching tweets and analysing sentiment..."):
                # Load models
                stopwords_model, stemmer_model, vectorizer, kmeans = (
                    load_legacy_models()
                )

                if all(
                    model is not None
                    for model in [stopwords_model, stemmer_model, vectorizer, kmeans]
                ):
                    # Convert dates to datetime objects
                    start_date = (
                        datetime.combine(filters["start_date"], datetime.min.time())
                        if filters["start_date"]
                        else None
                    )
                    end_date = (
                        datetime.combine(filters["end_date"], datetime.max.time())
                        if filters["end_date"]
                        else None
                    )

                    # Fetch tweets using Twitter API v2
                    tweets_data = None
                    if search_type == "Username":
                        tweets_data = st.session_state.twitter_client.get_user_tweets(
                            username=search_query,
                            max_tweets=tweet_limit,
                            start_time=start_date,
                            end_time=end_date,
                        )
                    else:
                        # Check if it's a hashtag or keyword
                        if search_query.startswith("#"):
                            tweets_data = st.session_state.twitter_client.search_tweets_by_hashtag(
                                hashtag=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_date,
                                end_time=end_date,
                            )
                        else:
                            tweets_data = st.session_state.twitter_client.search_tweets_by_keyword(
                                keyword=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_date,
                                end_time=end_date,
                            )

                    if tweets_data is not None and not tweets_data.empty:
                        # Process the data
                        processed_data = (
                            st.session_state.data_processor.process_tweets_dataframe(
                                tweets_data
                            )
                        )

                        if processed_data is not None and not processed_data.empty:
                            # Apply advanced filters
                            filtered_data = apply_filters_to_data(
                                processed_data, filters
                            )

                            if filtered_data is not None and not filtered_data.empty:
                                # Predict sentiment
                                sentiment_results = sentiment_predict(
                                    filtered_data,
                                    stopwords_model,
                                    stemmer_model,
                                    vectorizer,
                                    kmeans,
                                )

                                # Store in session state
                                st.session_state.tweets_data = processed_data
                                st.session_state.filtered_data = filtered_data
                                st.session_state.sentiment_results = sentiment_results
                                st.session_state.search_params = {
                                    "type": search_type,
                                    "query": search_query,
                                    "limit": tweet_limit,
                                    "filters": filters,
                                }

                                create_success_message(
                                    f"Successfully analysed {len(filtered_data)} tweets!"
                                )
                            else:
                                create_warning_message(
                                    "No tweets match the current filter criteria"
                                )
                        else:
                            create_warning_message("No tweets found after processing")
                    else:
                        create_warning_message(
                            "No tweets found for the given search criteria"
                        )
                else:
                    create_error_message("Failed to load sentiment analysis models")
        else:
            create_warning_message("Please enter a search query")

    # Display results if data is available
    if (
        st.session_state.tweets_data is not None
        and st.session_state.sentiment_results is not None
    ):
        tweets_data = st.session_state.tweets_data
        filtered_data = st.session_state.filtered_data
        sentiment_results = st.session_state.sentiment_results
        search_params = st.session_state.search_params

        # Show search parameters and filters
        with st.expander("🔍 Search Parameters & Filters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write(f"**Search Type:** {search_params['type']}")
                st.write(f"**Query:** {search_params['query']}")
                st.write(f"**Tweet Limit:** {search_params['limit']}")
            with col2:
                st.write(f"**Original Tweets:** {len(tweets_data)}")
                st.write(f"**Filtered Tweets:** {len(filtered_data)}")
                reduction = (
                    ((len(tweets_data) - len(filtered_data)) / len(tweets_data) * 100)
                    if len(tweets_data) > 0
                    else 0
                )
                st.write(f"**Reduction:** {reduction:.1f}%")
            with col3:
                st.write(f"**Region:** {filters['region']}")
                st.write(
                    f"**Languages:** {', '.join(filters['languages']) if filters['languages'] else 'All'}"
                )
                st.write(f"**Min Engagement:** {filters['min_engagement']}")

        # Filter summary
        create_filter_summary(filters)

        # Create tab navigation
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
            [
                "📊 Overview",
                "🗺️ Map",
                "📱 Tweet Feed",
                "🔍 Model Insights",
                "📈 Filter Analytics",
                "ℹ️ About & Ethics",
            ]
        )

        # Tab content
        with tab1:
            overview_tab(filtered_data, sentiment_results)

        with tab2:
            map_tab(filtered_data)

        with tab3:
            tweet_feed_tab(filtered_data)

        with tab4:
            model_insights_tab(filtered_data, sentiment_results)

        with tab5:
            st.header("📈 Filter Analytics")

            # Geographic visualization
            st.subheader("🌍 Geographic Distribution")
            geo_fig = create_geographic_visualization(filtered_data, filters["region"])
            st.plotly_chart(geo_fig, use_container_width=True)

            # Date range visualization
            st.subheader("📅 Temporal Distribution")
            date_fig = create_date_range_visualization(filtered_data)
            st.plotly_chart(date_fig, use_container_width=True)

            # Language distribution
            st.subheader("🗣️ Language Distribution")
            lang_fig = create_language_distribution(filtered_data)
            st.plotly_chart(lang_fig, use_container_width=True)

            # Filter statistics
            create_filter_statistics_dashboard()

        with tab6:
            about_ethics_tab()

    else:
        # Welcome message when no data is loaded
        st.markdown("---")
        st.markdown("### 🚀 Welcome to the Emotion-Aware NLP Dashboard")
        st.markdown(
            """
        This dashboard allows you to analyse emotions and sentiment in social media posts using Twitter API v2 with advanced filtering capabilities.

        **To get started:**
        1. Choose your search type (Username or Keyword/Hashtag)
        2. Enter your search query
        3. Select the number of tweets to analyse
        4. Configure advanced filters (geographic, date range, language, content)
        5. Click "Build Dashboard" to begin analysis

        **Advanced Features:**
        - Real-time geographic filtering (9 regions)
        - Flexible date range filtering (presets + custom)
        - Multi-language support (12 languages)
        - Content filtering (engagement, length)
        - Real-time filtering pipeline
        - Filter analytics and statistics
        """
        )

        # API Configuration Status
        with st.expander("⚙️ API Configuration Status"):
            if validate_config():
                create_success_message("Configuration is valid")
            else:
                create_warning_message(
                    "Configuration issues detected. Please check your .env file."
                )

            # Show configuration status
            st.write("**Required Environment Variables:**")
            required_vars = ["TWITTER_BEARER_TOKEN"]
            for var in required_vars:
                if config["twitter_api"].get(var.lower()):
                    st.write(f"✅ {var}: Configured")
                else:
                    st.write(f"❌ {var}: Missing")

        # Filter preview (if data available)
        if st.session_state.tweets_data is not None:
            st.markdown("### 👁️ Filter Preview")
            create_filter_preview(st.session_state.tweets_data, filters)

        # Sample data preview
        with st.expander("📊 Sample Analysis Preview"):
            st.markdown(
                """
            **Sample Sentiment Distribution:**
            - Positive: 45%
            - Neutral: 35%
            - Negative: 20%

            **Sample Engagement Metrics:**
            - Average Likes: 150
            - Average Retweets: 25
            - Average Replies: 10
            - Average Engagement: 35

            **Available Filters:**
            - Geographic: 9 regions (Worldwide, UK, US, Europe, Asia, Africa, Oceania, North America, South America)
            - Date Range: 7 presets + custom range
            - Languages: 12 supported languages
            - Content: Engagement and length filters
            """
            )

    # Footer
    create_footer()


if __name__ == "__main__":
    main()
