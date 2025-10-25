"""
Enhanced Streamlit Dashboard with Twitter API v2 Integration
"""

import pickle
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.ingestion import TwitterAPIClient, TwitterDataProcessor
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
from .tabs import (
    about_ethics_tab,
    create_tab_navigation,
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


def initialize_services():
    """Initialize Twitter API client and data processor"""
    if st.session_state.twitter_client is None:
        st.session_state.twitter_client = TwitterAPIClient()
    if st.session_state.data_processor is None:
        st.session_state.data_processor = TwitterDataProcessor()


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


def main():
    """Main dashboard function"""

    # Initialize services
    initialize_services()

    # Header
    create_header(
        "Real-Time Social Media Emotion & Sentiment Dashboard",
        "Analysing emotions and sentiment in social media posts",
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

    # Search controls
    search_type, search_query, tweet_limit = create_search_controls()

    # Date range filter
    st.sidebar.subheader("📅 Date Range Filter")
    use_date_filter = st.sidebar.checkbox("Enable date filtering", value=False)

    if use_date_filter:
        col1, col2 = st.sidebar.columns(2)
        with col1:
            start_date = st.date_input(
                "Start Date",
                value=date.today() - timedelta(days=7),
                help="Start date for tweet search",
            )
        with col2:
            end_date = st.date_input(
                "End Date", value=date.today(), help="End date for tweet search"
            )
    else:
        start_date = None
        end_date = None

    # Geographic filter
    st.sidebar.subheader("🌍 Geographic Filter")
    region = st.sidebar.selectbox(
        "Select Region",
        ["worldwide", "uk", "us", "europe", "asia"],
        index=0,
        help="Geographic region to filter tweets",
    )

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
                    start_datetime = (
                        datetime.combine(start_date, datetime.min.time())
                        if start_date
                        else None
                    )
                    end_datetime = (
                        datetime.combine(end_date, datetime.max.time())
                        if end_date
                        else None
                    )

                    # Fetch tweets using Twitter API v2
                    tweets_data = None
                    if search_type == "Username":
                        tweets_data = st.session_state.twitter_client.get_user_tweets(
                            username=search_query,
                            max_tweets=tweet_limit,
                            start_time=start_datetime,
                            end_time=end_datetime,
                        )
                    else:
                        # Check if it's a hashtag or keyword
                        if search_query.startswith("#"):
                            tweets_data = st.session_state.twitter_client.search_tweets_by_hashtag(
                                hashtag=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_datetime,
                                end_time=end_datetime,
                            )
                        else:
                            tweets_data = st.session_state.twitter_client.search_tweets_by_keyword(
                                keyword=search_query,
                                max_tweets=tweet_limit,
                                start_time=start_datetime,
                                end_time=end_datetime,
                            )

                    if tweets_data is not None and not tweets_data.empty:
                        # Process the data
                        processed_data = (
                            st.session_state.data_processor.process_tweets_dataframe(
                                tweets_data
                            )
                        )

                        # Apply additional filters
                        if region != "worldwide":
                            processed_data = st.session_state.data_processor.filter_by_geographic_region(
                                processed_data, region
                            )

                        if processed_data is not None and not processed_data.empty:
                            # Predict sentiment
                            sentiment_results = sentiment_predict(
                                processed_data,
                                stopwords_model,
                                stemmer_model,
                                vectorizer,
                                kmeans,
                            )

                            # Store in session state
                            st.session_state.tweets_data = processed_data
                            st.session_state.sentiment_results = sentiment_results
                            st.session_state.search_params = {
                                "type": search_type,
                                "query": search_query,
                                "limit": tweet_limit,
                                "start_date": start_date,
                                "end_date": end_date,
                                "region": region,
                            }

                            create_success_message(
                                f"Successfully analysed {len(processed_data)} tweets!"
                            )
                        else:
                            create_warning_message(
                                "No tweets found after processing and filtering"
                            )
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
        sentiment_results = st.session_state.sentiment_results
        search_params = st.session_state.search_params

        # Show search parameters
        with st.expander("🔍 Search Parameters"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.write(f"**Search Type:** {search_params['type']}")
                st.write(f"**Query:** {search_params['query']}")
            with col2:
                st.write(f"**Tweet Limit:** {search_params['limit']}")
                st.write(f"**Region:** {search_params['region']}")
            with col3:
                if search_params.get("start_date"):
                    st.write(f"**Start Date:** {search_params['start_date']}")
                if search_params.get("end_date"):
                    st.write(f"**End Date:** {search_params['end_date']}")

        # Create tab navigation
        tab1, tab2, tab3, tab4, tab5 = create_tab_navigation()

        # Tab content
        with tab1:
            overview_tab(tweets_data, sentiment_results)

        with tab2:
            map_tab(tweets_data)

        with tab3:
            tweet_feed_tab(tweets_data)

        with tab4:
            model_insights_tab(tweets_data, sentiment_results)

        with tab5:
            about_ethics_tab()

    else:
        # Welcome message when no data is loaded
        st.markdown("---")
        st.markdown("### 🚀 Welcome to the Emotion-Aware NLP Dashboard")
        st.markdown(
            """
        This dashboard allows you to analyse emotions and sentiment in social media posts using Twitter API v2.

        **To get started:**
        1. Choose your search type (Username or Keyword/Hashtag)
        2. Enter your search query
        3. Select the number of tweets to analyse
        4. Optionally set date range and geographic filters
        5. Click "Build Dashboard" to begin analysis

        **Features:**
        - Real-time sentiment analysis using Twitter API v2
        - Geographic visualisation
        - Tweet feed with engagement metrics
        - Model insights and explainability
        - Ethics and privacy information
        - GDPR-compliant data handling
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
            """
            )

    # Footer
    create_footer()


if __name__ == "__main__":
    main()
