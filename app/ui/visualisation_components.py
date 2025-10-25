"""
Enhanced visualization components for the dashboard
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.visualisation import (
    create_emotion_distribution_chart,
    create_emotion_stream,
    create_emotion_timeline_chart,
    create_engagement_analysis_chart,
    create_engagement_stream,
    create_folium_sentiment_map,
    create_geographic_distribution_chart,
    create_interactive_tweet_feed,
    create_plotly_geo_map,
    create_pydeck_sentiment_map,
    create_realtime_tweet_stream,
    create_sentiment_heatmap,
    create_sentiment_heatmap_map,
    create_sentiment_stream,
    create_sentiment_timeline_chart,
    create_tweet_timeline_stream,
)


def create_emotion_distribution_section(df: pd.DataFrame) -> None:
    """Create emotion distribution section with bar and pie charts"""

    st.subheader("😊 Emotion Distribution")

    if df is None or df.empty or "primary_emotion" not in df.columns:
        st.warning("No emotion data available")
        return

    # Chart type selection
    col1, col2 = st.columns(2)

    with col1:
        chart_type = st.radio(
            "Chart Type", ["Bar Chart", "Pie Chart"], key="emotion_chart_type"
        )

    with col2:
        st.slider("Max Emotions to Show", 5, 20, 10, key="emotion_max")

    # Create chart
    chart_type_param = "bar" if chart_type == "Bar Chart" else "pie"
    fig = create_emotion_distribution_chart(df, chart_type_param)

    st.plotly_chart(fig, use_container_width=True)

    # Emotion statistics
    st.subheader("📊 Emotion Statistics")

    emotion_counts = df["primary_emotion"].value_counts()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Emotions", len(emotion_counts))

    with col2:
        st.metric(
            "Most Common",
            emotion_counts.index[0] if not emotion_counts.empty else "N/A",
        )

    with col3:
        st.metric(
            "Most Common Count",
            emotion_counts.iloc[0] if not emotion_counts.empty else 0,
        )

    with col4:
        if not emotion_counts.empty:
            diversity = len(emotion_counts) / len(df) * 100
            st.metric("Emotion Diversity", f"{diversity:.1f}%")
        else:
            st.metric("Emotion Diversity", "0%")


def create_sentiment_timeline_section(df: pd.DataFrame) -> None:
    """Create sentiment timeline section"""

    st.subheader("📈 Sentiment Timeline")

    if df is None or df.empty or "datetime" not in df.columns:
        st.warning("No temporal data available")
        return

    # Check for sentiment data
    sentiment_col = None
    if "sentiment_label" in df.columns:
        sentiment_col = "sentiment_label"
    elif "sentiment" in df.columns:
        sentiment_col = "sentiment"

    if sentiment_col is None:
        st.warning("No sentiment data available")
        return

    # Time range selection
    col1, col2 = st.columns(2)

    with col1:
        st.selectbox(
            "Time Aggregation", ["Hour", "Day", "Week"], key="sentiment_time_agg"
        )

    with col2:
        show_trend = st.checkbox("Show Trend Line", value=True, key="sentiment_trend")

    # Create chart
    fig = create_sentiment_timeline_chart(df)

    if show_trend:
        # Add trend line (simplified)
        sentiment_values = df[sentiment_col].map(
            {
                "POSITIVE": 1,
                "NEGATIVE": -1,
                "NEUTRAL": 0,
                "Positive": 1,
                "Negative": -1,
                "Neutral": 0,
            }
        )

        # Calculate rolling average
        window_size = min(10, len(df))
        if window_size > 1:
            rolling_avg = sentiment_values.rolling(
                window=window_size, center=True
            ).mean()

            fig.add_trace(
                go.Scatter(
                    x=df["datetime"],
                    y=rolling_avg,
                    mode="lines",
                    name="Trend",
                    line={"color": "black", "width": 2, "dash": "dash"},
                )
            )

    st.plotly_chart(fig, use_container_width=True)

    # Sentiment statistics
    st.subheader("📊 Sentiment Statistics")

    sentiment_counts = df[sentiment_col].value_counts()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Tweets", len(df))

    with col2:
        if "POSITIVE" in sentiment_counts.index or "Positive" in sentiment_counts.index:
            pos_count = sentiment_counts.get("POSITIVE", 0) + sentiment_counts.get(
                "Positive", 0
            )
            pos_percentage = pos_count / len(df) * 100
            st.metric("Positive", f"{pos_percentage:.1f}%")
        else:
            st.metric("Positive", "0%")

    with col3:
        if "NEGATIVE" in sentiment_counts.index or "Negative" in sentiment_counts.index:
            neg_count = sentiment_counts.get("NEGATIVE", 0) + sentiment_counts.get(
                "Negative", 0
            )
            neg_percentage = neg_count / len(df) * 100
            st.metric("Negative", f"{neg_percentage:.1f}%")
        else:
            st.metric("Negative", "0%")

    with col4:
        if "NEUTRAL" in sentiment_counts.index or "Neutral" in sentiment_counts.index:
            neu_count = sentiment_counts.get("NEUTRAL", 0) + sentiment_counts.get(
                "Neutral", 0
            )
            neu_percentage = neu_count / len(df) * 100
            st.metric("Neutral", f"{neu_percentage:.1f}%")
        else:
            st.metric("Neutral", "0%")


def create_geographic_map_section(df: pd.DataFrame) -> None:
    """Create geographic map section with sentiment heatmap"""

    st.subheader("🗺️ Geographic Sentiment Map")

    if df is None or df.empty:
        st.warning("No data available for map visualization")
        return

    # Check for geographic data
    has_geo_data = "geo" in df.columns and df["geo"].notna().any()
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_geo_data and not has_place_data:
        st.warning("No geographic data available for map visualization")
        return

    # Map type selection
    col1, col2 = st.columns(2)

    with col1:
        map_type = st.selectbox(
            "Map Type",
            ["Plotly Scatter", "Plotly Heatmap", "Folium Interactive", "Pydeck 3D"],
            key="map_type",
        )

    with col2:
        st.checkbox("Show Legend", value=True, key="map_legend")

    # Create map based on selection
    if map_type == "Plotly Scatter":
        fig = create_plotly_geo_map(df)
        st.plotly_chart(fig, use_container_width=True)

    elif map_type == "Plotly Heatmap":
        fig = create_sentiment_heatmap_map(df)
        st.plotly_chart(fig, use_container_width=True)

    elif map_type == "Folium Interactive":
        folium_map = create_folium_sentiment_map(df)
        if folium_map:
            st.components.v1.html(folium_map._repr_html_(), height=600)
        else:
            st.warning("Folium map not available")

    elif map_type == "Pydeck 3D":
        pydeck_map = create_pydeck_sentiment_map(df)
        if pydeck_map:
            st.pydeck_chart(pydeck_map)
        else:
            st.warning("Pydeck map not available")

    # Geographic statistics
    st.subheader("📊 Geographic Statistics")

    if has_place_data:
        place_counts = df["place"].value_counts()

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Unique Locations", len(place_counts))

        with col2:
            st.metric(
                "Most Common Location",
                place_counts.index[0] if not place_counts.empty else "N/A",
            )

        with col3:
            st.metric(
                "Most Common Count",
                place_counts.iloc[0] if not place_counts.empty else 0,
            )

        with col4:
            geo_coverage = (df["place"].notna().sum() / len(df)) * 100
            st.metric("Geographic Coverage", f"{geo_coverage:.1f}%")

        # Top locations table
        st.subheader("🏆 Top Locations")
        st.dataframe(place_counts.head(10), use_container_width=True)


def create_realtime_stream_section(df: pd.DataFrame) -> None:
    """Create real-time tweet stream section"""

    st.subheader("📱 Real-Time Tweet Stream")

    if df is None or df.empty:
        st.warning("No tweet data available")
        return

    # Stream controls
    col1, col2, col3 = st.columns(3)

    with col1:
        max_tweets = st.slider("Max Tweets", 10, 100, 50, key="stream_max_tweets")

    with col2:
        stream_type = st.selectbox(
            "Stream Type",
            ["Engagement", "Timeline", "Sentiment", "Emotion"],
            key="stream_type",
        )

    with col3:
        st.checkbox("Auto Refresh", value=False, key="stream_auto_refresh")

    # Create stream based on type
    if stream_type == "Engagement":
        fig = create_engagement_stream(df)
    elif stream_type == "Timeline":
        fig = create_tweet_timeline_stream(df)
    elif stream_type == "Sentiment":
        fig = create_sentiment_stream(df)
    elif stream_type == "Emotion":
        fig = create_emotion_stream(df)
    else:
        fig = create_realtime_tweet_stream(df, max_tweets)

    st.plotly_chart(fig, use_container_width=True)

    # Interactive tweet feed
    st.subheader("📱 Interactive Tweet Feed")

    # Feed controls
    col1, col2, col3 = st.columns(3)

    with col1:
        tweets_per_page = st.selectbox(
            "Tweets per page", [10, 25, 50], index=1, key="feed_tweets_per_page"
        )

    with col2:
        sort_by = st.selectbox(
            "Sort by", ["Date", "Engagement", "Likes", "Retweets"], key="feed_sort_by"
        )

    with col3:
        filter_sentiment = st.selectbox(
            "Filter by Sentiment",
            ["All", "Positive", "Negative", "Neutral"],
            key="feed_filter_sentiment",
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

    # Apply sentiment filter
    if filter_sentiment != "All":
        sentiment_col = None
        if "sentiment_label" in df.columns:
            sentiment_col = "sentiment_label"
        elif "sentiment" in df.columns:
            sentiment_col = "sentiment"

        if sentiment_col:
            filtered_df = filtered_df[
                filtered_df[sentiment_col] == filter_sentiment.upper()
            ]

    # Display interactive feed
    create_interactive_tweet_feed(filtered_df, tweets_per_page)

    # Stream statistics
    st.subheader("📊 Stream Statistics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Tweets", len(df))

    with col2:
        if "engagement" in df.columns:
            avg_engagement = df["engagement"].mean()
            st.metric("Avg Engagement", f"{avg_engagement:.1f}")
        else:
            st.metric("Avg Engagement", "N/A")

    with col3:
        if "datetime" in df.columns:
            time_range = (
                df["datetime"].max() - df["datetime"].min()
            ).total_seconds() / 3600
            st.metric("Time Range (hours)", f"{time_range:.1f}")
        else:
            st.metric("Time Range", "N/A")

    with col4:
        if "lang" in df.columns:
            unique_langs = df["lang"].nunique()
            st.metric("Languages", unique_langs)
        else:
            st.metric("Languages", "N/A")


def create_advanced_visualizations_section(df: pd.DataFrame) -> None:
    """Create advanced visualizations section"""

    st.subheader("🔬 Advanced Visualizations")

    if df is None or df.empty:
        st.warning("No data available for advanced visualizations")
        return

    # Visualization type selection
    viz_type = st.selectbox(
        "Visualization Type",
        [
            "Sentiment Heatmap",
            "Engagement Analysis",
            "Emotion Timeline",
            "Geographic Distribution",
        ],
        key="advanced_viz_type",
    )

    if viz_type == "Sentiment Heatmap":
        st.subheader("🌡️ Sentiment Heatmap")
        fig = create_sentiment_heatmap(df)
        st.plotly_chart(fig, use_container_width=True)

        # Heatmap statistics
        st.subheader("📊 Heatmap Statistics")

        if "datetime" in df.columns:
            df["hour"] = df["datetime"].dt.hour
            df["day"] = df["datetime"].dt.day_name()

            # Find peak sentiment times
            sentiment_col = None
            if "sentiment_label" in df.columns:
                sentiment_col = "sentiment_label"
            elif "sentiment" in df.columns:
                sentiment_col = "sentiment"

            if sentiment_col:
                hourly_sentiment = (
                    df.groupby(["hour", sentiment_col]).size().unstack(fill_value=0)
                )

                col1, col2, col3 = st.columns(3)

                with col1:
                    # Peak positive hour
                    if (
                        "POSITIVE" in hourly_sentiment.columns
                        or "Positive" in hourly_sentiment.columns
                    ):
                        pos_col = (
                            "POSITIVE"
                            if "POSITIVE" in hourly_sentiment.columns
                            else "Positive"
                        )
                        peak_pos_hour = hourly_sentiment[pos_col].idxmax()
                        st.metric("Peak Positive Hour", f"{peak_pos_hour}:00")
                    else:
                        st.metric("Peak Positive Hour", "N/A")

                with col2:
                    # Peak negative hour
                    if (
                        "NEGATIVE" in hourly_sentiment.columns
                        or "Negative" in hourly_sentiment.columns
                    ):
                        neg_col = (
                            "NEGATIVE"
                            if "NEGATIVE" in hourly_sentiment.columns
                            else "Negative"
                        )
                        peak_neg_hour = hourly_sentiment[neg_col].idxmax()
                        st.metric("Peak Negative Hour", f"{peak_neg_hour}:00")
                    else:
                        st.metric("Peak Negative Hour", "N/A")

                with col3:
                    # Most active hour
                    total_hourly = df.groupby("hour").size()
                    most_active_hour = total_hourly.idxmax()
                    st.metric("Most Active Hour", f"{most_active_hour}:00")

    elif viz_type == "Engagement Analysis":
        st.subheader("📈 Engagement Analysis")
        fig = create_engagement_analysis_chart(df)
        st.plotly_chart(fig, use_container_width=True)

        # Engagement statistics
        st.subheader("📊 Engagement Statistics")

        if "engagement" in df.columns:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Avg Engagement", f"{df['engagement'].mean():.1f}")

            with col2:
                st.metric("Max Engagement", f"{df['engagement'].max():.0f}")

            with col3:
                st.metric("Min Engagement", f"{df['engagement'].min():.0f}")

            with col4:
                st.metric("Median Engagement", f"{df['engagement'].median():.1f}")

    elif viz_type == "Emotion Timeline":
        st.subheader("😊 Emotion Timeline")
        fig = create_emotion_timeline_chart(df)
        st.plotly_chart(fig, use_container_width=True)

        # Emotion timeline statistics
        st.subheader("📊 Emotion Timeline Statistics")

        if "primary_emotion" in df.columns and "datetime" in df.columns:
            emotion_counts = df["primary_emotion"].value_counts()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Most Common Emotion",
                    emotion_counts.index[0] if not emotion_counts.empty else "N/A",
                )

            with col2:
                st.metric(
                    "Emotion Count",
                    emotion_counts.iloc[0] if not emotion_counts.empty else 0,
                )

            with col3:
                emotion_diversity = len(emotion_counts) / len(df) * 100
                st.metric("Emotion Diversity", f"{emotion_diversity:.1f}%")

    elif viz_type == "Geographic Distribution":
        st.subheader("🌍 Geographic Distribution")
        fig = create_geographic_distribution_chart(df)
        st.plotly_chart(fig, use_container_width=True)

        # Geographic statistics
        st.subheader("📊 Geographic Statistics")

        if "place" in df.columns:
            place_counts = df["place"].value_counts()

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Unique Locations", len(place_counts))

            with col2:
                st.metric(
                    "Most Common Location",
                    place_counts.index[0] if not place_counts.empty else "N/A",
                )

            with col3:
                geo_coverage = (df["place"].notna().sum() / len(df)) * 100
                st.metric("Geographic Coverage", f"{geo_coverage:.1f}%")


def create_visualization_dashboard(df: pd.DataFrame) -> None:
    """Create comprehensive visualization dashboard"""

    st.header("📊 Advanced Visualizations")

    if df is None or df.empty:
        st.warning("No data available for visualization")
        return

    # Create tabs for different visualization types
    tabs = st.tabs(
        [
            "😊 Emotion Distribution",
            "📈 Sentiment Timeline",
            "🗺️ Geographic Map",
            "📱 Real-Time Stream",
            "🔬 Advanced Visualizations",
        ]
    )

    with tabs[0]:
        create_emotion_distribution_section(df)

    with tabs[1]:
        create_sentiment_timeline_section(df)

    with tabs[2]:
        create_geographic_map_section(df)

    with tabs[3]:
        create_realtime_stream_section(df)

    with tabs[4]:
        create_advanced_visualizations_section(df)
