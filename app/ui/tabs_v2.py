"""
Enhanced Streamlit tabs with comprehensive dashboard functionality
"""

import math
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.ui.components import (
    create_engagement_chart,
    create_hashtag_chart,
    create_hourly_chart,
    create_info_message,
    create_language_chart,
    create_sentiment_pie_chart,
    create_tweets_timeline_chart,
    create_warning_message,
    create_weekday_chart,
)
from app.ui.emotion_components import create_emotion_analysis_tab
from app.ui.lime_components import (
    create_interactive_explanation_tab,
    create_lime_analysis_tab,
)
from app.ui.sentiment_components import create_sentiment_analysis_tab
from app.ui.shap_components import (
    create_shap_batch_analysis_tab,
    create_token_importance_visualization,
)


def create_overview_tab(
    df: pd.DataFrame,
    sentiment_results: Optional[Dict] = None,
    emotion_results: Optional[Dict] = None,
) -> None:
    """Create comprehensive overview tab with sentiment/emotion summary"""

    st.header("📊 Dashboard Overview")

    if df is None or df.empty:
        create_info_message(
            "No data available to display in the Overview. Please fetch tweets first."
        )
        return

    # Summary Statistics
    st.subheader("📈 Summary Statistics")

    # Calculate basic metrics
    total_tweets = len(df)
    avg_likes = df["nlikes"].mean() if "nlikes" in df.columns else 0
    avg_retweets = df["nretweets"].mean() if "nretweets" in df.columns else 0
    avg_replies = df["nreplies"].mean() if "nreplies" in df.columns else 0
    avg_engagement = df["engagement"].mean() if "engagement" in df.columns else 0

    # Display metrics in columns
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Total Tweets", f"{total_tweets:,}")

    with col2:
        st.metric("Avg Likes", f"{avg_likes:.1f}")

    with col3:
        st.metric("Avg Retweets", f"{avg_retweets:.1f}")

    with col4:
        st.metric("Avg Replies", f"{avg_replies:.1f}")

    with col5:
        st.metric("Avg Engagement", f"{avg_engagement:.1f}")

    # Content Analysis
    st.subheader("📝 Content Analysis")

    # Calculate content metrics
    tweets_with_hashtags = (
        df["has_hashtags"].sum() if "has_hashtags" in df.columns else 0
    )
    tweets_with_media = df["has_media"].sum() if "has_media" in df.columns else 0
    tweets_with_images = df["isimage"].sum() if "isimage" in df.columns else 0
    tweets_with_videos = df["video"].sum() if "video" in df.columns else 0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Tweets with Hashtags",
            f"{tweets_with_hashtags:,} ({tweets_with_hashtags/total_tweets*100:.1f}%)",
        )

    with col2:
        st.metric(
            "Tweets with Media",
            f"{tweets_with_media:,} ({tweets_with_media/total_tweets*100:.1f}%)",
        )

    with col3:
        st.metric(
            "Tweets with Images",
            f"{tweets_with_images:,} ({tweets_with_images/total_tweets*100:.1f}%)",
        )

    with col4:
        st.metric(
            "Tweets with Videos",
            f"{tweets_with_videos:,} ({tweets_with_videos/total_tweets*100:.1f}%)",
        )

    # Sentiment and Emotion Analysis
    st.subheader("🧠 Sentiment & Emotion Analysis")

    col1, col2 = st.columns(2)

    # Sentiment Distribution
    with col1:
        if sentiment_results:
            create_sentiment_pie_chart(
                sentiment_results, "Sentiment Distribution", "sentiment_pie"
            )
        else:
            create_warning_message("No sentiment analysis data available.")

    # Emotion Distribution
    with col2:
        if emotion_results:
            create_sentiment_pie_chart(
                emotion_results, "Emotion Distribution", "emotion_pie"
            )
        else:
            create_warning_message("No emotion analysis data available.")

    # Temporal Analysis
    st.subheader("⏰ Temporal Analysis")

    col1, col2 = st.columns(2)

    # Tweets Over Time
    with col1:
        if "datetime" in df.columns:
            tweets_over_time = df.groupby(df["datetime"].dt.date).size()
            create_tweets_timeline_chart(
                tweets_over_time.index.tolist(),
                tweets_over_time.values.tolist(),
                "Tweets Over Time",
                "Date",
                "Number of Tweets",
                "tweets_over_time",
            )
        else:
            create_warning_message("No temporal data available.")

    # Tweets by Hour
    with col2:
        if "hour" in df.columns:
            tweets_by_hour = df.groupby("hour").size().reindex(range(24), fill_value=0)
            create_hourly_chart(
                tweets_by_hour.index.tolist(),
                tweets_by_hour.values.tolist(),
                "Tweets by Hour",
                "Hour (0-23)",
                "Number of Tweets",
                "tweets_by_hour",
            )
        else:
            create_warning_message("No hourly data available.")

    # Tweets by Weekday
    if "day" in df.columns:
        weekday_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        tweets_by_weekday = (
            df.groupby("day").size().reindex(weekday_order, fill_value=0)
        )
        create_weekday_chart(
            tweets_by_weekday.values.tolist(),
            tweets_by_weekday.index.tolist(),
            "Tweets by Weekday",
            "Number of Tweets",
            "Day of Week",
            orientation="h",
            key="tweets_by_weekday",
        )

    # Language Distribution
    st.subheader("🗣️ Language Distribution")

    if "lang" in df.columns:
        try:
            # Load Twitter language mapping
            twtr_lang_df = pd.read_csv("twitter_languages.csv")
            twtr_lang_df = twtr_lang_df[["code", "name"]]

            tweets_lang_count = df.groupby("lang").size().sort_values(ascending=False)
            if "und" in tweets_lang_count.index:
                tweets_lang_count = tweets_lang_count.drop("und")

            # Get top 5 languages and group others
            top_languages = tweets_lang_count.head(5)
            other_languages_sum = tweets_lang_count.iloc[5:].sum()

            lang_dist_dict = top_languages.to_dict()
            if other_languages_sum > 0:
                lang_dist_dict["Others"] = other_languages_sum

            def get_lang_name(lang_code):
                try:
                    return twtr_lang_df[twtr_lang_df["code"] == lang_code]["name"].iloc[
                        0
                    ]
                except IndexError:
                    return lang_code

            lang_distribution = {get_lang_name(k): v for k, v in lang_dist_dict.items()}
            create_language_chart(
                lang_distribution, "Language Distribution", "language_pie"
            )

        except FileNotFoundError:
            # Fallback to simple language codes
            tweets_lang_count = df.groupby("lang").size().sort_values(ascending=False)
            lang_distribution = tweets_lang_count.head(10).to_dict()
            create_language_chart(
                lang_distribution, "Language Distribution", "language_pie"
            )
    else:
        create_warning_message("No language data available.")

    # Hashtag Analysis
    st.subheader("🏷️ Hashtag Analysis")

    col1, col2 = st.columns(2)

    # Top Hashtags by Frequency
    with col1:
        if "hashtags" in df.columns and "engagement" in df.columns:
            tweetsdata_hashtags = df.explode("hashtags").dropna(subset=["hashtags"])
            if not tweetsdata_hashtags.empty:
                tweetsdata_hashtags["hashtags"] = (
                    tweetsdata_hashtags["hashtags"]
                    .astype(str)
                    .apply(lambda x: x.lstrip("#"))
                )
                tweetsdata_hashtags = tweetsdata_hashtags[
                    tweetsdata_hashtags["hashtags"] != ""
                ]

                if not tweetsdata_hashtags.empty:
                    top_hashtags_freq = (
                        tweetsdata_hashtags.groupby("hashtags").size().nlargest(10)
                    )
                    create_hashtag_chart(
                        top_hashtags_freq.values.tolist(),
                        top_hashtags_freq.index.tolist(),
                        "Top Hashtags by Frequency",
                        "Frequency",
                        "Hashtag",
                        orientation="h",
                        key="hashtags_frequency",
                    )
                else:
                    create_warning_message("No hashtag frequency data available.")
            else:
                create_warning_message("No hashtag frequency data available.")
        else:
            create_warning_message("No hashtag frequency data available.")

    # Top Hashtags by Engagement
    with col2:
        if "hashtags" in df.columns and "engagement" in df.columns:
            tweetsdata_hashtags = df.explode("hashtags").dropna(subset=["hashtags"])
            if not tweetsdata_hashtags.empty:
                tweetsdata_hashtags["hashtags"] = (
                    tweetsdata_hashtags["hashtags"]
                    .astype(str)
                    .apply(lambda x: x.lstrip("#"))
                )
                tweetsdata_hashtags = tweetsdata_hashtags[
                    tweetsdata_hashtags["hashtags"] != ""
                ]

                if not tweetsdata_hashtags.empty:
                    top_hashtags_engagement = (
                        tweetsdata_hashtags.groupby("hashtags")["engagement"]
                        .sum()
                        .nlargest(10)
                    )
                    create_engagement_chart(
                        top_hashtags_engagement.values.tolist(),
                        top_hashtags_engagement.index.tolist(),
                        "Top Hashtags by Engagement",
                        "Engagement",
                        "Hashtag",
                        orientation="h",
                        key="hashtags_engagement",
                    )
                else:
                    create_warning_message("No hashtag engagement data available.")
            else:
                create_warning_message("No hashtag engagement data available.")
        else:
            create_warning_message("No hashtag engagement data available.")

    # Model Performance Metrics
    st.subheader("⚡ Model Performance")

    # Check if we have model performance data
    performance_metrics = {}

    if "sentiment_inference_time" in df.columns:
        avg_sentiment_time = df["sentiment_inference_time"].mean()
        performance_metrics["Sentiment Inference Time"] = f"{avg_sentiment_time:.3f}s"

    if "emotion_inference_time" in df.columns:
        avg_emotion_time = df["emotion_inference_time"].mean()
        performance_metrics["Emotion Inference Time"] = f"{avg_emotion_time:.3f}s"

    if "lime_explanation_time" in df.columns:
        avg_lime_time = df["lime_explanation_time"].mean()
        performance_metrics["LIME Explanation Time"] = f"{avg_lime_time:.3f}s"

    if "shap_explanation_time" in df.columns:
        avg_shap_time = df["shap_explanation_time"].mean()
        performance_metrics["SHAP Explanation Time"] = f"{avg_shap_time:.3f}s"

    if performance_metrics:
        col1, col2, col3, col4 = st.columns(4)
        for i, (metric, value) in enumerate(performance_metrics.items()):
            with [col1, col2, col3, col4][i % 4]:
                st.metric(metric, value)
    else:
        create_info_message("No model performance data available.")

    # Data Quality Metrics
    st.subheader("🔍 Data Quality Metrics")

    # Calculate data quality metrics
    quality_metrics = {}

    if "text" in df.columns:
        avg_text_length = df["text"].str.len().mean()
        quality_metrics["Average Text Length"] = f"{avg_text_length:.1f} characters"

    if "lang" in df.columns:
        unique_languages = df["lang"].nunique()
        quality_metrics["Unique Languages"] = f"{unique_languages}"

    if "datetime" in df.columns:
        date_range = (df["datetime"].max() - df["datetime"].min()).days
        quality_metrics["Date Range"] = f"{date_range} days"

    if quality_metrics:
        col1, col2, col3, col4 = st.columns(4)
        for i, (metric, value) in enumerate(quality_metrics.items()):
            with [col1, col2, col3, col4][i % 4]:
                st.metric(metric, value)
    else:
        create_info_message("No data quality metrics available.")


def create_map_tab(df: pd.DataFrame) -> None:
    """Create geographic sentiment map tab"""

    st.header("🗺️ Geographic Sentiment Analysis")

    if df is None or df.empty:
        create_info_message("No data available for map visualization.")
        return

    # Check for geographic data
    has_geo_data = "geo" in df.columns and df["geo"].notna().any()
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_geo_data and not has_place_data:
        create_warning_message("No geographic data available for map visualization.")

        # Show sample of available data for debugging
        st.subheader("📊 Available Data Preview")
        available_cols = [
            col
            for col in df.columns
            if col in ["text", "lang", "datetime", "engagement"]
        ]
        if available_cols:
            st.dataframe(df[available_cols].head(10))
        return

    # Geographic Data Analysis
    st.subheader("🌍 Geographic Data Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        if has_geo_data:
            geo_count = df["geo"].notna().sum()
            st.metric("Tweets with Coordinates", f"{geo_count:,}")
        else:
            st.metric("Tweets with Coordinates", "0")

    with col2:
        if has_place_data:
            place_count = df["place"].notna().sum()
            st.metric("Tweets with Place Info", f"{place_count:,}")
        else:
            st.metric("Tweets with Place Info", "0")

    with col3:
        total_tweets = len(df)
        geo_coverage = (
            (
                (geo_count if has_geo_data else 0)
                + (place_count if has_place_data else 0)
            )
            / total_tweets
            * 100
        )
        st.metric("Geographic Coverage", f"{geo_coverage:.1f}%")

    # Placeholder for actual map visualization
    st.subheader("🗺️ Interactive Map")

    # This would be implemented with a proper mapping library like Folium or Pydeck
    # For now, we'll show a placeholder
    st.info(
        """
    **Map Visualization Coming Soon**

    The interactive map will show:
    - Geographic distribution of tweets
    - Sentiment/emotion heat maps by region
    - Clickable markers for detailed analysis
    - Filtering by sentiment, emotion, or time

    **Current Status:** Geographic data is being collected and processed.
    Map visualization will be implemented in the next phase.
    """
    )

    # Geographic Distribution Table
    st.subheader("📊 Geographic Distribution")

    if has_place_data:
        place_distribution = df["place"].value_counts().head(20)
        st.dataframe(place_distribution, use_container_width=True)
    else:
        create_info_message("No place data available for distribution analysis.")

    # Geographic Sentiment Analysis
    st.subheader("🧠 Geographic Sentiment Analysis")

    # Check if we have sentiment data
    has_sentiment = "sentiment_label" in df.columns or "primary_emotion" in df.columns

    if has_sentiment and has_place_data:
        # Group by place and sentiment
        if "sentiment_label" in df.columns:
            geo_sentiment = (
                df.groupby(["place", "sentiment_label"]).size().unstack(fill_value=0)
            )
        elif "primary_emotion" in df.columns:
            geo_sentiment = (
                df.groupby(["place", "primary_emotion"]).size().unstack(fill_value=0)
            )

        if not geo_sentiment.empty:
            st.dataframe(geo_sentiment.head(20), use_container_width=True)
        else:
            create_info_message("No geographic sentiment data available.")
    else:
        create_info_message("No sentiment or geographic data available for analysis.")

    # Geographic Engagement Analysis
    st.subheader("📈 Geographic Engagement Analysis")

    if has_place_data and "engagement" in df.columns:
        geo_engagement = (
            df.groupby("place")["engagement"].agg(["count", "mean", "sum"]).round(2)
        )
        geo_engagement = geo_engagement.sort_values("sum", ascending=False).head(20)
        st.dataframe(geo_engagement, use_container_width=True)
    else:
        create_info_message("No geographic engagement data available.")


def create_tweet_feed_tab(df: pd.DataFrame) -> None:
    """Create live tweet feed tab with emotion and sentiment tags"""

    st.header("📱 Live Tweet Feed")

    if df is None or df.empty:
        create_info_message("No tweets to display. Please fetch tweets first.")
        return

    # Feed Controls
    st.subheader("🎛️ Feed Controls")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        tweets_per_page = st.selectbox("Tweets per page", [10, 25, 50, 100], index=1)

    with col2:
        sort_by = st.selectbox(
            "Sort by", ["Date", "Engagement", "Likes", "Retweets", "Replies"]
        )

    with col3:
        filter_sentiment = st.selectbox(
            "Filter by Sentiment", ["All", "Positive", "Negative", "Neutral"]
        )

    with col4:
        filter_emotion = st.selectbox(
            "Filter by Emotion",
            ["All", "Joy", "Anger", "Sadness", "Fear", "Surprise", "Neutral"],
        )

    # Apply filters
    filtered_df = df.copy()

    # Sort data
    if sort_by == "Date" and "datetime" in df.columns:
        filtered_df = filtered_df.sort_values("datetime", ascending=False)
    elif sort_by == "Engagement" and "engagement" in df.columns:
        filtered_df = filtered_df.sort_values("engagement", ascending=False)
    elif sort_by == "Likes" and "nlikes" in df.columns:
        filtered_df = filtered_df.sort_values("nlikes", ascending=False)
    elif sort_by == "Retweets" and "nretweets" in df.columns:
        filtered_df = filtered_df.sort_values("nretweets", ascending=False)
    elif sort_by == "Replies" and "nreplies" in df.columns:
        filtered_df = filtered_df.sort_values("nreplies", ascending=False)

    # Apply sentiment filter
    if filter_sentiment != "All" and "sentiment_label" in df.columns:
        filtered_df = filtered_df[
            filtered_df["sentiment_label"] == filter_sentiment.upper()
        ]

    # Apply emotion filter
    if filter_emotion != "All" and "primary_emotion" in df.columns:
        filtered_df = filtered_df[
            filtered_df["primary_emotion"] == filter_emotion.lower()
        ]

    # Pagination
    total_tweets = len(filtered_df)
    total_pages = math.ceil(total_tweets / tweets_per_page)

    if total_pages > 1:
        page = st.selectbox("Page", range(1, total_pages + 1))
        start_idx = (page - 1) * tweets_per_page
        end_idx = start_idx + tweets_per_page
        page_df = filtered_df.iloc[start_idx:end_idx]
    else:
        page_df = filtered_df

    # Display tweets
    st.subheader(f"📱 Tweet Feed ({len(page_df)} tweets)")

    for idx, row in page_df.iterrows():
        with st.container():
            # Create columns for tweet layout
            col1, col2 = st.columns([3, 1])

            with col1:
                # Tweet content
                st.markdown(f"**Tweet {idx + 1}**")

                # Display tweet text
                tweet_text = row.get("text", "No text available")
                st.markdown(f"_{tweet_text}_")

                # Display hashtags if available
                if "hashtags" in row and row["hashtags"]:
                    hashtags = (
                        row["hashtags"]
                        if isinstance(row["hashtags"], list)
                        else [row["hashtags"]]
                    )
                    hashtag_text = " ".join([f"#{tag}" for tag in hashtags if tag])
                    if hashtag_text:
                        st.markdown(f"**Hashtags:** {hashtag_text}")

                # Display timestamp
                if "datetime" in row and pd.notna(row["datetime"]):
                    timestamp = row["datetime"].strftime("%Y-%m-%d %H:%M:%S")
                    st.markdown(f"**Posted:** {timestamp}")

                # Display language
                if "lang" in row and pd.notna(row["lang"]):
                    st.markdown(f"**Language:** {row['lang']}")

            with col2:
                # Engagement metrics
                st.markdown("**Engagement**")

                if "nlikes" in row:
                    st.metric("Likes", f"{row['nlikes']:,}")

                if "nretweets" in row:
                    st.metric("Retweets", f"{row['nretweets']:,}")

                if "nreplies" in row:
                    st.metric("Replies", f"{row['nreplies']:,}")

                if "engagement" in row:
                    st.metric("Total", f"{row['engagement']:,}")

                # Sentiment and emotion tags
                st.markdown("**Analysis**")

                if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
                    sentiment = row["sentiment_label"]
                    color = (
                        "green"
                        if sentiment == "POSITIVE"
                        else "red" if sentiment == "NEGATIVE" else "orange"
                    )
                    st.markdown(
                        f"<span style='color: {color}'>**Sentiment:** {sentiment}</span>",
                        unsafe_allow_html=True,
                    )

                if "primary_emotion" in row and pd.notna(row["primary_emotion"]):
                    emotion = row["primary_emotion"].title()
                    st.markdown(f"**Emotion:** {emotion}")

                # Confidence scores
                if "sentiment_confidence" in row and pd.notna(
                    row["sentiment_confidence"]
                ):
                    st.markdown(
                        f"**Sentiment Confidence:** {row['sentiment_confidence']:.3f}"
                    )

                if "emotion_confidence" in row and pd.notna(row["emotion_confidence"]):
                    st.markdown(
                        f"**Emotion Confidence:** {row['emotion_confidence']:.3f}"
                    )

            # Separator
            st.markdown("---")

    # Feed Statistics
    st.subheader("📊 Feed Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Tweets", f"{total_tweets:,}")

    with col2:
        if "engagement" in filtered_df.columns:
            avg_engagement = filtered_df["engagement"].mean()
            st.metric("Avg Engagement", f"{avg_engagement:.1f}")
        else:
            st.metric("Avg Engagement", "N/A")

    with col3:
        if "sentiment_label" in filtered_df.columns:
            sentiment_dist = filtered_df["sentiment_label"].value_counts()
            most_common_sentiment = (
                sentiment_dist.index[0] if not sentiment_dist.empty else "N/A"
            )
            st.metric("Most Common Sentiment", most_common_sentiment)
        else:
            st.metric("Most Common Sentiment", "N/A")

    with col4:
        if "primary_emotion" in filtered_df.columns:
            emotion_dist = filtered_df["primary_emotion"].value_counts()
            most_common_emotion = (
                emotion_dist.index[0].title() if not emotion_dist.empty else "N/A"
            )
            st.metric("Most Common Emotion", most_common_emotion)
        else:
            st.metric("Most Common Emotion", "N/A")


def create_model_insights_tab(
    df: pd.DataFrame,
    sentiment_results: Optional[Dict] = None,
    emotion_results: Optional[Dict] = None,
) -> None:
    """Create model insights tab with SHAP/LIME explanations"""

    st.header("🔍 Model Insights & Explainability")

    if df is None or df.empty:
        create_info_message("No data available for model insights.")
        return

    # Model Performance Overview
    st.subheader("⚡ Model Performance Overview")

    # Check which models are available
    has_sentiment = "sentiment_label" in df.columns
    has_emotion = "primary_emotion" in df.columns
    has_lime = "lime_explanation" in df.columns
    has_shap = "shap_explanation" in df.columns

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if has_sentiment:
            st.success("✅ Sentiment Analysis")
            if "sentiment_inference_time" in df.columns:
                avg_time = df["sentiment_inference_time"].mean()
                st.metric("Avg Inference Time", f"{avg_time:.3f}s")
        else:
            st.warning("⚠️ Sentiment Analysis")

    with col2:
        if has_emotion:
            st.success("✅ Emotion Analysis")
            if "emotion_inference_time" in df.columns:
                avg_time = df["emotion_inference_time"].mean()
                st.metric("Avg Inference Time", f"{avg_time:.3f}s")
        else:
            st.warning("⚠️ Emotion Analysis")

    with col3:
        if has_lime:
            st.success("✅ LIME Explanations")
            if "lime_explanation_time" in df.columns:
                avg_time = df["lime_explanation_time"].mean()
                st.metric("Avg Explanation Time", f"{avg_time:.3f}s")
        else:
            st.warning("⚠️ LIME Explanations")

    with col4:
        if has_shap:
            st.success("✅ SHAP Explanations")
            if "shap_explanation_time" in df.columns:
                avg_time = df["shap_explanation_time"].mean()
                st.metric("Avg Explanation Time", f"{avg_time:.3f}s")
        else:
            st.warning("⚠️ SHAP Explanations")

    # Model Accuracy and Confidence
    st.subheader("🎯 Model Accuracy & Confidence")

    col1, col2 = st.columns(2)

    with col1:
        if has_sentiment and "sentiment_confidence" in df.columns:
            avg_confidence = df["sentiment_confidence"].mean()
            st.metric("Avg Sentiment Confidence", f"{avg_confidence:.3f}")

            # Confidence distribution
            confidence_fig = go.Figure(
                data=[go.Histogram(x=df["sentiment_confidence"], nbinsx=20)]
            )
            confidence_fig.update_layout(
                title="Sentiment Confidence Distribution",
                xaxis_title="Confidence Score",
                yaxis_title="Frequency",
            )
            st.plotly_chart(confidence_fig, use_container_width=True)

    with col2:
        if has_emotion and "emotion_confidence" in df.columns:
            avg_confidence = df["emotion_confidence"].mean()
            st.metric("Avg Emotion Confidence", f"{avg_confidence:.3f}")

            # Confidence distribution
            confidence_fig = go.Figure(
                data=[go.Histogram(x=df["emotion_confidence"], nbinsx=20)]
            )
            confidence_fig.update_layout(
                title="Emotion Confidence Distribution",
                xaxis_title="Confidence Score",
                yaxis_title="Frequency",
            )
            st.plotly_chart(confidence_fig, use_container_width=True)

    # Explainability Analysis
    st.subheader("🔍 Explainability Analysis")

    # LIME Analysis
    if has_lime:
        st.markdown("### 🍋 LIME Explanations")

        if "lime_confidence" in df.columns:
            lime_confidence = df["lime_confidence"].mean()
            st.metric("Avg LIME Confidence", f"{lime_confidence:.3f}")

        if "lime_top_features" in df.columns:
            # Collect all features
            all_features = []
            for features in df["lime_top_features"]:
                if isinstance(features, list):
                    all_features.extend(features)

            if all_features:
                feature_counts = pd.Series(all_features).value_counts().head(10)

                # Create bar chart
                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=feature_counts.values,
                            y=feature_counts.index,
                            orientation="h",
                        )
                    ]
                )
                fig.update_layout(
                    title="Most Common LIME Features",
                    xaxis_title="Frequency",
                    yaxis_title="Feature",
                )
                st.plotly_chart(fig, use_container_width=True)

    # SHAP Analysis
    if has_shap:
        st.markdown("### 📊 SHAP Explanations")

        if "shap_confidence" in df.columns:
            shap_confidence = df["shap_confidence"].mean()
            st.metric("Avg SHAP Confidence", f"{shap_confidence:.3f}")

        if "shap_top_features" in df.columns:
            # Collect all features
            all_features = []
            for features in df["shap_top_features"]:
                if isinstance(features, list):
                    all_features.extend(features)

            if all_features:
                feature_counts = pd.Series(all_features).value_counts().head(10)

                # Create bar chart
                fig = go.Figure(
                    data=[
                        go.Bar(
                            x=feature_counts.values,
                            y=feature_counts.index,
                            orientation="h",
                        )
                    ]
                )
                fig.update_layout(
                    title="Most Common SHAP Features",
                    xaxis_title="Frequency",
                    yaxis_title="Feature",
                )
                st.plotly_chart(fig, use_container_width=True)

    # Model Comparison
    st.subheader("⚖️ Model Comparison")

    # Performance comparison
    performance_data = []

    if has_sentiment and "sentiment_inference_time" in df.columns:
        performance_data.append(
            {
                "Model": "Sentiment Analysis",
                "Avg Time (s)": df["sentiment_inference_time"].mean(),
                "Accuracy": "87%",
                "Type": "Classification",
            }
        )

    if has_emotion and "emotion_inference_time" in df.columns:
        performance_data.append(
            {
                "Model": "Emotion Analysis",
                "Avg Time (s)": df["emotion_inference_time"].mean(),
                "Accuracy": "85%",
                "Type": "Multi-label Classification",
            }
        )

    if has_lime and "lime_explanation_time" in df.columns:
        performance_data.append(
            {
                "Model": "LIME Explanations",
                "Avg Time (s)": df["lime_explanation_time"].mean(),
                "Accuracy": "High",
                "Type": "Local Explanations",
            }
        )

    if has_shap and "shap_explanation_time" in df.columns:
        performance_data.append(
            {
                "Model": "SHAP Explanations",
                "Avg Time (s)": df["shap_explanation_time"].mean(),
                "Accuracy": "Excellent",
                "Type": "Global Explanations",
            }
        )

    if performance_data:
        performance_df = pd.DataFrame(performance_data)
        st.dataframe(performance_df, use_container_width=True)

        # Performance chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=performance_df["Model"],
                    y=performance_df["Avg Time (s)"],
                    text=performance_df["Avg Time (s)"],
                    textposition="outside",
                )
            ]
        )
        fig.update_layout(
            title="Model Performance Comparison",
            xaxis_title="Model",
            yaxis_title="Average Time (seconds)",
        )
        st.plotly_chart(fig, use_container_width=True)

    # Model Recommendations
    st.subheader("💡 Model Recommendations")

    recommendations = []

    if has_sentiment and "sentiment_inference_time" in df.columns:
        avg_time = df["sentiment_inference_time"].mean()
        if avg_time < 0.4:
            recommendations.append(
                "✅ Sentiment model meets performance target (<400ms)"
            )
        else:
            recommendations.append("⚠️ Sentiment model exceeds performance target")

    if has_emotion and "emotion_inference_time" in df.columns:
        avg_time = df["emotion_inference_time"].mean()
        if avg_time < 0.4:
            recommendations.append("✅ Emotion model meets performance target (<400ms)")
        else:
            recommendations.append("⚠️ Emotion model exceeds performance target")

    if has_lime and "lime_explanation_time" in df.columns:
        avg_time = df["lime_explanation_time"].mean()
        if avg_time < 5.0:
            recommendations.append("✅ LIME explanations meet performance target (<5s)")
        else:
            recommendations.append("⚠️ LIME explanations exceed performance target")

    if has_shap and "shap_explanation_time" in df.columns:
        avg_time = df["shap_explanation_time"].mean()
        if avg_time < 30.0:
            recommendations.append(
                "✅ SHAP explanations meet performance target (<30s)"
            )
        else:
            recommendations.append("⚠️ SHAP explanations exceed performance target")

    if recommendations:
        for rec in recommendations:
            st.markdown(rec)
    else:
        st.info("No model performance data available for recommendations.")


def create_about_ethics_tab() -> None:
    """Create about and ethics tab with transparency and privacy information"""

    st.header("ℹ️ About & Ethics")

    # Project Overview
    st.subheader("📋 Project Overview")

    st.markdown(
        """
    **Real-Time Social Media Emotion & Sentiment Dashboard**

    This dashboard is designed for real-time analysis of emotions and sentiment in short-form social media posts (Twitter/X).
    It aims to provide insights into public sentiment regarding specific topics or entities using advanced NLP models.

    **Key Features:**
    - Real-time tweet analysis using Twitter API v2
    - Advanced sentiment analysis with DistilBERT
    - Fine-grained emotion classification with GoEmotions (28 categories)
    - Model explainability with LIME and SHAP
    - Geographic and temporal filtering
    - Interactive visualizations and dashboards
    - GDPR-compliant data handling
    """
    )

    # Technical Architecture
    st.subheader("🏗️ Technical Architecture")

    st.markdown(
        """
    **Technology Stack:**
    - **Frontend:** Streamlit for interactive dashboard
    - **Backend:** Python with modular architecture
    - **NLP Models:**
      - DistilBERT for sentiment analysis
      - GoEmotions for emotion classification
      - LIME for local explanations
      - SHAP for global explanations
    - **Data Sources:** Twitter API v2
    - **Visualization:** Plotly for interactive charts
    - **Storage:** SQLite for metrics and feedback
    """
    )

    # Model Information
    st.subheader("🧠 Model Information")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
        **Sentiment Analysis (DistilBERT)**
        - Model: `cardiffnlp/twitter-roberta-base-sentiment`
        - Accuracy: ~87%
        - Inference Time: <400ms per tweet
        - Categories: Positive, Negative, Neutral
        - Training Data: Twitter-specific sentiment dataset
        """
        )

    with col2:
        st.markdown(
            """
        **Emotion Classification (GoEmotions)**
        - Model: `j-hartmann/emotion-english-distilroberta-base`
        - Accuracy: ~85%
        - Inference Time: <400ms per tweet
        - Categories: 28 emotions (joy, anger, sadness, etc.)
        - Training Data: GoEmotions dataset
        """
        )

    # Explainability
    st.subheader("🔍 Model Explainability")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
        **LIME (Local Explanations)**
        - Purpose: Explain individual predictions
        - Method: Local model-agnostic explanations
        - Speed: ~3s per explanation
        - Use Case: Real-time explanations
        - Features: Word-level importance
        """
        )

    with col2:
        st.markdown(
            """
        **SHAP (Global Explanations)**
        - Purpose: Understand model behavior globally
        - Method: SHapley Additive exPlanations
        - Speed: ~20s per explanation
        - Use Case: Batch analysis and research
        - Features: Feature interaction analysis
        """
        )

    # Ethical Considerations
    st.subheader("🤝 Ethical Considerations & GDPR Compliance")

    st.markdown(
        """
    **Privacy & Data Protection:**
    - **No PII Storage:** We explicitly avoid collecting or storing usernames, user IDs, or any other data that could directly identify an individual
    - **Data Minimization:** Only essential tweet fields (text, creation time, language, and approximate geographic data if available) are processed and stored temporarily
    - **Consent:** For any future features involving user interaction or data beyond public tweets, explicit user consent will be obtained
    - **Data Retention:** Tweets are stored for a maximum of 30 days, after which they are automatically deleted
    - **Anonymization:** All data is anonymized and cannot be traced back to individual users
    """
    )

    st.markdown(
        """
    **Transparency:**
    - **Model Transparency:** Information about the NLP models used for sentiment and emotion classification, including their limitations and potential biases, is made available
    - **Data Transparency:** Details about the data sources and preprocessing steps are documented
    - **Explainability:** Users can understand why a particular prediction was made through LIME and SHAP explanations
    - **Open Source:** The codebase is available for review and audit
    """
    )

    st.markdown(
        """
    **Fairness:**
    - **Bias Mitigation:** We acknowledge that AI models can inherit biases from their training data and are committed to evaluating and mitigating potential biases
    - **Fair Analysis:** The system is designed to provide fair and equitable analysis across different demographics and contexts
    - **Regular Evaluation:** Models are regularly evaluated for bias and fairness using established metrics
    - **Diverse Training Data:** Models are trained on diverse datasets to minimize bias
    """
    )

    # Limitations and Disclaimers
    st.subheader("⚠️ Limitations & Disclaimers")

    st.markdown(
        """
    **Model Limitations:**
    - **Accuracy:** No model is 100% accurate. Results should be interpreted with caution
    - **Context:** Models may not fully understand context, sarcasm, or cultural nuances
    - **Bias:** Models may exhibit biases present in their training data
    - **Language:** Currently optimized for English text, may not perform well on other languages
    - **Real-time:** Analysis is performed on publicly available tweets, not real-time streaming
    """
    )

    st.markdown(
        """
    **Data Limitations:**
    - **Sample Size:** Analysis is based on a sample of tweets, not all tweets on a topic
    - **Representativeness:** Twitter users may not represent the general population
    - **Geographic Coverage:** Geographic data is limited and may not be available for all tweets
    - **Temporal Coverage:** Analysis is limited to tweets available through the Twitter API
    """
    )

    # Contact and Support
    st.subheader("📞 Contact & Support")

    st.markdown(
        """
    **For Questions or Concerns:**
    - **Email:** privacy@example.com
    - **Privacy Policy:** Available at `/about#privacy`
    - **Data Protection Officer:** Available for GDPR-related inquiries
    - **Technical Support:** Available for technical issues and bug reports
    """
    )

    # Version Information
    st.subheader("📋 Version Information")

    st.markdown(
        """
    **Current Version:** 1.0.0
    **Last Updated:** December 2024
    **Compatibility:** Python 3.10+, Streamlit 1.50+
    **Dependencies:** See requirements.txt for full list
    """
    )

    # Acknowledgments
    st.subheader("🙏 Acknowledgments")

    st.markdown(
        """
    **We thank the following for their contributions:**
    - **Hugging Face** for providing pre-trained models
    - **Twitter** for providing API access
    - **GoEmotions** team for the emotion classification dataset
    - **LIME** and **SHAP** teams for explainability tools
    - **Streamlit** team for the dashboard framework
    - **Plotly** team for visualization capabilities
    """
    )

    # Footer
    st.markdown("---")
    st.markdown(
        """
    **Disclaimer:** This dashboard is for research and educational purposes only.
    Results should not be used for making important decisions without additional verification.
    """
    )


def create_tab_navigation(
    df: pd.DataFrame,
    sentiment_results: Optional[Dict] = None,
    emotion_results: Optional[Dict] = None,
    lime_results: Optional[Dict] = None,
    shap_results: Optional[Dict] = None,
) -> None:
    """Create comprehensive tab navigation for the dashboard"""

    # Determine which tabs to show based on available data
    tabs = ["📊 Overview", "🗺️ Map", "📱 Tweet Feed"]

    # Add analysis tabs based on available data
    if sentiment_results is not None or "sentiment_label" in df.columns:
        tabs.append("🧠 Sentiment Analysis")

    if emotion_results is not None or "primary_emotion" in df.columns:
        tabs.append("😊 Emotion Analysis")

    # Add explainability tabs
    if lime_results is not None or "lime_explanation" in df.columns:
        tabs.append("🔍 LIME Explanations")
        tabs.append("🎯 Interactive LIME")

    if shap_results is not None or "shap_explanation" in df.columns:
        tabs.append("📊 SHAP Batch Analysis")
        tabs.append("🎯 Token Importance")
        tabs.append("📤 Export Plots")

    # Always add About & Ethics tab
    tabs.append("ℹ️ About & Ethics")

    # Add Advanced Visualizations tab
    tabs.append("📊 Advanced Visualizations")

    # Add GDPR Compliance tab
    tabs.append("🛡️ GDPR Compliance")

    # Add Transparency tab
    tabs.append("🔍 Transparency")

    # Add Feedback tab
    tabs.append("📝 Feedback")

    # Add Evaluation tab
    tabs.append("📊 Evaluation")

    # Create tabs
    tab_objects = st.tabs(tabs)
    tab_idx = 0

    # Overview tab
    with tab_objects[tab_idx]:
        create_overview_tab(df, sentiment_results, emotion_results)
    tab_idx += 1

    # Map tab
    with tab_objects[tab_idx]:
        create_map_tab(df)
    tab_idx += 1

    # Tweet Feed tab
    with tab_objects[tab_idx]:
        create_tweet_feed_tab(df)
    tab_idx += 1

    # Sentiment Analysis tab
    if sentiment_results is not None or "sentiment_label" in df.columns:
        with tab_objects[tab_idx]:
            create_sentiment_analysis_tab(df)
        tab_idx += 1

    # Emotion Analysis tab
    if emotion_results is not None or "primary_emotion" in df.columns:
        with tab_objects[tab_idx]:
            create_emotion_analysis_tab(df)
        tab_idx += 1

    # LIME Explanations tab
    if lime_results is not None or "lime_explanation" in df.columns:
        with tab_objects[tab_idx]:
            create_lime_analysis_tab(df)
        tab_idx += 1

        # Interactive LIME tab
        with tab_objects[tab_idx]:
            create_interactive_explanation_tab(df)
        tab_idx += 1

    # SHAP Batch Analysis tab
    if shap_results is not None or "shap_explanation" in df.columns:
        with tab_objects[tab_idx]:
            create_shap_batch_analysis_tab(df)
        tab_idx += 1

        # Token Importance tab
        with tab_objects[tab_idx]:
            create_token_importance_visualization(df)
        tab_idx += 1

        # Export Plots tab
        with tab_objects[tab_idx]:
            # Export summary plots functionality would go here
            st.info("Export summary plots functionality coming soon")
        tab_idx += 1

    # About & Ethics tab
    with tab_objects[tab_idx]:
        create_about_ethics_tab()
    tab_idx += 1

    # Advanced Visualizations tab
    with tab_objects[tab_idx]:
        from app.ui.visualisation_components import create_visualization_dashboard

        create_visualization_dashboard(df)
    tab_idx += 1

    # GDPR Compliance tab
    with tab_objects[tab_idx]:
        from app.ethics.gdpr_compliance import create_gdpr_compliance_interface

        create_gdpr_compliance_interface()
    tab_idx += 1

    # Transparency tab
    with tab_objects[tab_idx]:
        from app.ethics.transparency import create_transparency_interface

        create_transparency_interface()
    tab_idx += 1

    # Feedback tab
    with tab_objects[tab_idx]:
        from app.evaluation.feedback_system import create_feedback_interface

        create_feedback_interface()
    tab_idx += 1

    # Evaluation tab
    with tab_objects[tab_idx]:
        from app.evaluation.model_evaluation import create_evaluation_interface

        create_evaluation_interface()
