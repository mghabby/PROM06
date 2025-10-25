"""
Enhanced Streamlit Dashboard with Tab Navigation
"""

import pickle
import re
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import twint

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from config.settings import get_config

from .components import (
    create_error_message,
    create_footer,
    create_header,
    create_info_message,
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
    for review in df["tweet"]:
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


def fetch_tweets_by_username(username: str, limit: int) -> Optional[pd.DataFrame]:
    """Fetch tweets by username using Twint"""
    try:
        s = time.time()
        t = twint.Config()
        t.Search = f"from:@{username}"
        t.Store_object = True
        t.Limit = limit
        t.Pandas = True

        twint.run.Search(t)

        e = time.time()
        create_info_message(f"Tweet fetching completed in {e-s:.2f} seconds")

        tweetsdata = twint.storage.panda.Tweets_df

        if tweetsdata.shape[0] == 0:
            create_warning_message("No tweets found for this username")
            return None

        # Filter and process columns
        tweetsdata = tweetsdata[
            [
                "date",
                "timezone",
                "place",
                "tweet",
                "language",
                "hashtags",
                "day",
                "hour",
                "link",
                "urls",
                "photos",
                "video",
                "nlikes",
                "nreplies",
                "nretweets",
            ]
        ]
        tweetsdata["date"] = pd.to_datetime(tweetsdata["date"])
        tweetsdata.rename(columns={"date": "datetime"}, inplace=True)
        tweetsdata["date"] = tweetsdata["datetime"].dt.date
        tweetsdata["engagement"] = tweetsdata["nreplies"] + tweetsdata["nretweets"]

        return tweetsdata

    except Exception as e:
        create_error_message(f"Error fetching tweets: {e}")
        return None


def fetch_tweets_by_keyword(keyword: str, limit: int) -> Optional[pd.DataFrame]:
    """Fetch tweets by keyword using Twint"""
    try:
        c = twint.Config()
        c.Search = keyword
        c.Limit = limit
        c.Pandas = True

        twint.run.Search(c)

        querydata = twint.storage.panda.Tweets_df

        if querydata.shape[0] == 0:
            create_warning_message("No tweets found for this keyword")
            return None

        # Filter and process columns
        querydata = querydata[
            [
                "date",
                "timezone",
                "place",
                "tweet",
                "language",
                "hashtags",
                "day",
                "hour",
                "link",
                "urls",
                "photos",
                "video",
                "nlikes",
                "nreplies",
                "nretweets",
            ]
        ]
        querydata["engagement"] = querydata["nreplies"] + querydata["nretweets"]
        querydata["date"] = pd.to_datetime(querydata["date"])
        querydata.rename(columns={"date": "datetime"}, inplace=True)
        querydata["date"] = querydata["datetime"].dt.date

        return querydata

    except Exception as e:
        create_error_message(f"Error fetching tweets: {e}")
        return None


def main():
    """Main dashboard function"""

    # Header
    create_header(
        "Real-Time Social Media Emotion & Sentiment Dashboard",
        "Analysing emotions and sentiment in social media posts",
    )

    # Sidebar for controls
    create_sidebar_header()

    # Search controls
    search_type, search_query, tweet_limit = create_search_controls()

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
                    # Fetch tweets
                    if search_type == "Username":
                        tweets_data = fetch_tweets_by_username(
                            search_query, tweet_limit
                        )
                    else:
                        tweets_data = fetch_tweets_by_keyword(search_query, tweet_limit)

                    if tweets_data is not None:
                        # Predict sentiment
                        sentiment_results = sentiment_predict(
                            tweets_data,
                            stopwords_model,
                            stemmer_model,
                            vectorizer,
                            kmeans,
                        )

                        # Store in session state
                        st.session_state.tweets_data = tweets_data
                        st.session_state.sentiment_results = sentiment_results
                        st.session_state.search_params = {
                            "type": search_type,
                            "query": search_query,
                            "limit": tweet_limit,
                        }

                        create_success_message(
                            f"Successfully analysed {len(tweets_data)} tweets!"
                        )
                    else:
                        create_error_message("Failed to fetch tweets")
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
        This dashboard allows you to analyse emotions and sentiment in social media posts.

        **To get started:**
        1. Choose your search type (Username or Keyword)
        2. Enter your search query
        3. Select the number of tweets to analyse
        4. Click "Build Dashboard" to begin analysis

        **Features:**
        - Real-time sentiment analysis
        - Geographic visualisation
        - Tweet feed with engagement metrics
        - Model insights and explainability
        - Ethics and privacy information
        """
        )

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
