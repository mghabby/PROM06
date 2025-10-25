"""
Tab components for the Streamlit dashboard
"""

from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .components import (
    create_engagement_chart,
    create_hashtag_chart,
    create_hourly_chart,
    create_language_chart,
    create_sentiment_pie_chart,
    create_tweet_feed,
    create_tweets_timeline_chart,
    create_weekday_chart,
)


def overview_tab(df: pd.DataFrame, sentiment_results: Dict[str, int]) -> None:
    """Overview tab with summary statistics and key charts"""
    st.header("📊 Overview")

    # Summary metrics
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Tweets", len(df))

    with col2:
        avg_likes = df["nlikes"].mean()
        st.metric("Avg Likes", f"{avg_likes:,.0f}")

    with col3:
        avg_retweets = df["nretweets"].mean()
        st.metric("Avg Retweets", f"{avg_retweets:,.0f}")

    with col4:
        avg_replies = df["nreplies"].mean()
        st.metric("Avg Replies", f"{avg_replies:,.0f}")

    with col5:
        avg_engagement = df["engagement"].mean()
        st.metric("Avg Engagement", f"{avg_engagement:,.0f}")

    # Content analysis
    st.subheader("📈 Content Analysis")

    col1, col2, col3 = st.columns(3)

    with col1:
        tweets_with_hash = df[df["hashtags"].apply(lambda x: len(x) > 0)].shape[0]
        hash_percentage = round(tweets_with_hash / len(df) * 100, 1)
        st.metric("Tweets with Hashtags", f"{hash_percentage}%")

    with col2:
        tweets_with_images = df[df["photos"].apply(lambda x: len(x) > 0)].shape[0]
        image_percentage = round(tweets_with_images / len(df) * 100, 1)
        st.metric("Tweets with Images", f"{image_percentage}%")

    with col3:
        tweets_with_videos = df[df["video"] == 1].shape[0]
        video_percentage = round(tweets_with_videos / len(df) * 100, 1)
        st.metric("Tweets with Videos", f"{video_percentage}%")

    # Key charts
    st.subheader("📊 Key Visualisations")

    # Row 1: Sentiment and Timeline
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            create_sentiment_pie_chart(sentiment_results), use_container_width=True
        )

    with col2:
        st.plotly_chart(create_tweets_timeline_chart(df), use_container_width=True)

    # Row 2: Language and Weekdays
    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(create_language_chart(df), use_container_width=True)

    with col2:
        st.plotly_chart(create_weekday_chart(df), use_container_width=True)


def map_tab(df: pd.DataFrame) -> None:
    """Map tab for geographic visualisation"""
    st.header("🗺️ Geographic Analysis")

    # Check if we have geographic data
    if "place" in df.columns and df["place"].notna().any():
        st.subheader("📍 Tweet Locations")

        # Create a simple location chart (placeholder for now)
        location_data = df["place"].value_counts().head(10)

        if len(location_data) > 0:
            fig = go.Figure(
                data=[
                    go.Bar(
                        x=location_data.values,
                        y=location_data.index,
                        orientation="h",
                        marker={"color": "rgba(50, 171, 90, 0.6)"},
                    )
                ]
            )

            fig.update_layout(
                title="Top Tweet Locations",
                xaxis_title="Number of Tweets",
                yaxis_title="Location",
                font={"size": 16},
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No location data available in the current dataset")
    else:
        st.info(
            "Geographic filtering and visualisation will be available in the next version"
        )

        # Placeholder for future map implementation
        st.subheader("🚧 Coming Soon")
        st.markdown(
            """
        - Interactive world map with sentiment heatmap
        - Regional sentiment analysis
        - Geographic filtering capabilities
        - Real-time location-based insights
        """
        )


def tweet_feed_tab(df: pd.DataFrame) -> None:
    """Tweet feed tab for live tweet display"""
    st.header("📱 Tweet Feed")

    # Controls
    col1, col2 = st.columns(2)

    with col1:
        max_tweets = st.slider("Number of tweets to display", 10, 100, 20)

    with col2:
        sort_by = st.selectbox(
            "Sort by", ["Most Recent", "Most Liked", "Most Retweeted", "Most Engaged"]
        )

    # Sort data based on selection
    if sort_by == "Most Recent":
        sorted_df = df.sort_values("datetime", ascending=False)
    elif sort_by == "Most Liked":
        sorted_df = df.sort_values("nlikes", ascending=False)
    elif sort_by == "Most Retweeted":
        sorted_df = df.sort_values("nretweets", ascending=False)
    else:  # Most Engaged
        sorted_df = df.sort_values("engagement", ascending=False)

    # Display tweets
    create_tweet_feed(sorted_df, max_tweets)


def model_insights_tab(df: pd.DataFrame, sentiment_results: Dict[str, int]) -> None:
    """Model insights tab for SHAP and LIME analysis"""
    st.header("🔍 Model Insights")

    # Sentiment analysis insights
    st.subheader("📊 Sentiment Analysis Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(
            create_sentiment_pie_chart(sentiment_results), use_container_width=True
        )

    with col2:
        # Sentiment distribution stats
        total_tweets = sum(sentiment_results.values())
        st.metric("Total Analysed Tweets", total_tweets)

        for sentiment, count in sentiment_results.items():
            percentage = (count / total_tweets) * 100 if total_tweets > 0 else 0
            st.metric(f"{sentiment} Tweets", f"{count} ({percentage:.1f}%)")

    # Temporal analysis
    st.subheader("⏰ Temporal Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.plotly_chart(create_hourly_chart(df), use_container_width=True)

    with col2:
        st.plotly_chart(create_engagement_chart(df), use_container_width=True)

    # Hashtag analysis
    st.subheader("🏷️ Hashtag Analysis")
    st.plotly_chart(create_hashtag_chart(df), use_container_width=True)

    # Placeholder for LIME and SHAP
    st.subheader("🔬 Explainability Features")
    st.info(
        "LIME and SHAP explainability features will be available in the next version"
    )

    with st.expander("🚧 Coming Soon"):
        st.markdown(
            """
        **LIME (Local Interpretable Model-agnostic Explanations)**
        - Real-time word-level explanations for individual tweets
        - Interactive explanation visualisations
        - Feature importance analysis

        **SHAP (SHapley Additive exPlanations)**
        - Batch analysis of model predictions
        - Global feature importance
        - Model transparency insights
        """
        )


def about_ethics_tab() -> None:
    """About & Ethics tab for transparency and privacy information"""
    st.header("ℹ️ About & Ethics")

    # Project information
    st.subheader("📋 Project Information")
    st.markdown(
        """
    **Real-Time Social Media Emotion & Sentiment Dashboard**

    This dashboard serves as the practical artefact for an MSc dissertation titled:
    *"Emotion Classification in Social Media: Building a Dashboard for Public Sentiment Analysis."*

    **Author**: Mina R.R. Ghabrial
    **Institution**: [University Name]
    **Supervisor**: [Supervisor Name]
    **Year**: 2024
    """
    )

    # Technical details
    st.subheader("🔧 Technical Details")
    st.markdown(
        """
    **Framework**: Streamlit
    **NLP Models**: TF-IDF + K-means (Legacy), DistilBERT (Upcoming)
    **Data Source**: Twitter API v2
    **Visualisation**: Plotly
    **Deployment**: Docker + Cloud Platform
    """
    )

    # Ethics and privacy
    st.subheader("🛡️ Ethics & Privacy")
    st.markdown(
        """
    **GDPR Compliance**
    - No personal identifiable information (PII) is stored
    - Only tweet content, timestamps, and engagement metrics are collected
    - User consent is obtained before data collection
    - Data retention period: 30 days maximum

    **Responsible AI**
    - Model transparency and explainability features
    - Bias evaluation and mitigation strategies
    - Fairness considerations in model development
    - Regular model performance monitoring
    """
    )

    # Data usage
    st.subheader("📊 Data Usage")
    st.markdown(
        """
    **Data Collection**
    - Tweets are collected via Twitter API v2
    - Only public tweets are analysed
    - No private or protected content is accessed
    - Rate limiting is implemented to respect API terms

    **Data Processing**
    - Text preprocessing and cleaning
    - Sentiment and emotion classification
    - Statistical analysis and visualisation
    - No data is shared with third parties
    """
    )

    # Limitations
    st.subheader("⚠️ Limitations")
    st.markdown(
        """
    **Current Limitations**
    - English language support only (MVP)
    - Basic sentiment classification (3 categories)
    - Limited geographic filtering
    - No real-time streaming (batch processing)

    **Future Improvements**
    - Multilingual support
    - Fine-grained emotion classification
    - Real-time streaming capabilities
    - Advanced geographic filtering
    - Enhanced explainability features
    """
    )

    # Contact information
    st.subheader("📞 Contact")
    st.markdown(
        """
    **For questions, issues, or contributions:**
    - GitHub: [Repository Link]
    - Email: [Contact Email]
    - LinkedIn: [Profile Link]
    """
    )

    # Acknowledgments
    st.subheader("🙏 Acknowledgments")
    st.markdown(
        """
    - Base repository: [TwitterDash](https://github.com/gautamanirudh/twitterdash)
    - GoEmotions dataset: Demszky et al. (2020)
    - LIME: Ribeiro et al. (2016)
    - SHAP: Lundberg & Lee (2017)
    - Twitter API documentation and support
    """
    )


def create_tab_navigation() -> str:
    """Create tab navigation and return selected tab"""
    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📊 Overview",
            "🗺️ Map",
            "📱 Tweet Feed",
            "🔍 Model Insights",
            "ℹ️ About & Ethics",
        ]
    )

    return tab1, tab2, tab3, tab4, tab5
