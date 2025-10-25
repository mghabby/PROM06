"""
Real-time tweet stream visualization components
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))


def create_realtime_tweet_stream(df: pd.DataFrame, max_tweets: int = 50) -> go.Figure:
    """
    Create real-time tweet stream visualization with sentiment/emotion tags

    Args:
        df: DataFrame with tweet data
        max_tweets: Maximum number of tweets to display

    Returns:
        Plotly figure
    """
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No tweet data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Sort by datetime (most recent first)
    if "datetime" in df.columns:
        df_sorted = df.sort_values("datetime", ascending=False).head(max_tweets)
    else:
        df_sorted = df.head(max_tweets)

    # Create timeline visualization
    fig = go.Figure()

    # Define colors for sentiments
    sentiment_colors = {
        "POSITIVE": "#2E8B57",
        "NEGATIVE": "#DC143C",
        "NEUTRAL": "#C0C0C0",
        "Positive": "#2E8B57",
        "Negative": "#DC143C",
        "Neutral": "#C0C0C0",
    }

    # Define colors for emotions
    emotion_colors = {
        "joy": "#FFD700",
        "excitement": "#FF6B6B",
        "gratitude": "#4ECDC4",
        "love": "#FF69B4",
        "optimism": "#98FB98",
        "admiration": "#87CEEB",
        "amusement": "#DDA0DD",
        "approval": "#90EE90",
        "caring": "#F0E68C",
        "curiosity": "#FFA07A",
        "desire": "#FF6347",
        "disappointment": "#D3D3D3",
        "disapproval": "#A9A9A9",
        "disgust": "#8B4513",
        "embarrassment": "#CD853F",
        "fear": "#800080",
        "grief": "#2F4F4F",
        "nervousness": "#FF8C00",
        "neutral": "#C0C0C0",
        "anger": "#DC143C",
        "annoyance": "#B22222",
        "confusion": "#4682B4",
        "sadness": "#4169E1",
        "surprise": "#FF1493",
        "pride": "#32CD32",
        "relief": "#00CED1",
    }

    # Create scatter plot for tweets
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        # Determine color based on sentiment or emotion
        color = "#C0C0C0"  # Default gray

        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            color = sentiment_colors.get(row["sentiment_label"], "#C0C0C0")
        elif "primary_emotion" in row and pd.notna(row["primary_emotion"]):
            color = emotion_colors.get(row["primary_emotion"], "#C0C0C0")

        # Create hover text
        hover_text = f"Tweet {i+1}<br>"
        if "text" in row:
            hover_text += f"Text: {row['text'][:100]}...<br>"
        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            hover_text += f"Sentiment: {row['sentiment_label']}<br>"
        if "primary_emotion" in row and pd.notna(row["primary_emotion"]):
            hover_text += f"Emotion: {row['primary_emotion']}<br>"
        if "datetime" in row and pd.notna(row["datetime"]):
            hover_text += f"Time: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
        if "engagement" in row and pd.notna(row["engagement"]):
            hover_text += f"Engagement: {row['engagement']}"

        fig.add_trace(
            go.Scatter(
                x=[i],
                y=[row.get("engagement", 0)],
                mode="markers",
                marker={
                    "size": 15,
                    "color": color,
                    "opacity": 0.7,
                    "line": {"width": 2, "color": "black"},
                },
                hovertemplate=hover_text + "<extra></extra>",
                name=f"Tweet {i+1}",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Real-Time Tweet Stream",
        xaxis_title="Tweet Index",
        yaxis_title="Engagement",
        title_x=0.5,
        height=500,
        hovermode="closest",
    )

    return fig


def create_tweet_timeline_stream(df: pd.DataFrame) -> go.Figure:
    """
    Create tweet timeline stream showing tweets over time

    Args:
        df: DataFrame with tweet data

    Returns:
        Plotly figure
    """
    if df is None or df.empty or "datetime" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No temporal data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Sort by datetime
    df_sorted = df.sort_values("datetime")

    # Create timeline
    fig = go.Figure()

    # Define colors for sentiments
    sentiment_colors = {
        "POSITIVE": "#2E8B57",
        "NEGATIVE": "#DC143C",
        "NEUTRAL": "#C0C0C0",
        "Positive": "#2E8B57",
        "Negative": "#DC143C",
        "Neutral": "#C0C0C0",
    }

    # Add tweets as points on timeline
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        # Determine color based on sentiment
        color = "#C0C0C0"  # Default gray

        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            color = sentiment_colors.get(row["sentiment_label"], "#C0C0C0")

        # Create hover text
        hover_text = f"Tweet {i+1}<br>"
        if "text" in row:
            hover_text += f"Text: {row['text'][:100]}...<br>"
        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            hover_text += f"Sentiment: {row['sentiment_label']}<br>"
        if "datetime" in row and pd.notna(row["datetime"]):
            hover_text += f"Time: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
        if "engagement" in row and pd.notna(row["engagement"]):
            hover_text += f"Engagement: {row['engagement']}"

        fig.add_trace(
            go.Scatter(
                x=[row["datetime"]],
                y=[i],
                mode="markers",
                marker={
                    "size": 10,
                    "color": color,
                    "opacity": 0.7,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate=hover_text + "<extra></extra>",
                name=f"Tweet {i+1}",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Tweet Timeline Stream",
        xaxis_title="Time",
        yaxis_title="Tweet Index",
        title_x=0.5,
        height=500,
        hovermode="closest",
    )

    return fig


def create_engagement_stream(df: pd.DataFrame) -> go.Figure:
    """
    Create engagement stream showing engagement over time

    Args:
        df: DataFrame with tweet data

    Returns:
        Plotly figure
    """
    if (
        df is None
        or df.empty
        or "datetime" not in df.columns
        or "engagement" not in df.columns
    ):
        fig = go.Figure()
        fig.add_annotation(
            text="No engagement or temporal data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Sort by datetime
    df_sorted = df.sort_values("datetime")

    # Create engagement stream
    fig = go.Figure()

    # Define colors for sentiments
    sentiment_colors = {
        "POSITIVE": "#2E8B57",
        "NEGATIVE": "#DC143C",
        "NEUTRAL": "#C0C0C0",
        "Positive": "#2E8B57",
        "Negative": "#DC143C",
        "Neutral": "#C0C0C0",
    }

    # Add engagement points
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        # Determine color based on sentiment
        color = "#C0C0C0"  # Default gray

        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            color = sentiment_colors.get(row["sentiment_label"], "#C0C0C0")

        # Create hover text
        hover_text = f"Tweet {i+1}<br>"
        if "text" in row:
            hover_text += f"Text: {row['text'][:100]}...<br>"
        if "sentiment_label" in row and pd.notna(row["sentiment_label"]):
            hover_text += f"Sentiment: {row['sentiment_label']}<br>"
        if "datetime" in row and pd.notna(row["datetime"]):
            hover_text += f"Time: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
        if "engagement" in row and pd.notna(row["engagement"]):
            hover_text += f"Engagement: {row['engagement']}"

        fig.add_trace(
            go.Scatter(
                x=[row["datetime"]],
                y=[row["engagement"]],
                mode="markers",
                marker={
                    "size": 12,
                    "color": color,
                    "opacity": 0.7,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate=hover_text + "<extra></extra>",
                name=f"Tweet {i+1}",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Engagement Stream Over Time",
        xaxis_title="Time",
        yaxis_title="Engagement",
        title_x=0.5,
        height=500,
        hovermode="closest",
    )

    return fig


def create_sentiment_stream(df: pd.DataFrame) -> go.Figure:
    """
    Create sentiment stream showing sentiment changes over time

    Args:
        df: DataFrame with tweet data

    Returns:
        Plotly figure
    """
    if df is None or df.empty or "datetime" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No temporal data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Check for sentiment data
    sentiment_col = None
    if "sentiment_label" in df.columns:
        sentiment_col = "sentiment_label"
    elif "sentiment" in df.columns:
        sentiment_col = "sentiment"

    if sentiment_col is None:
        fig = go.Figure()
        fig.add_annotation(
            text="No sentiment data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Sort by datetime
    df_sorted = df.sort_values("datetime")

    # Create sentiment stream
    fig = go.Figure()

    # Define sentiment values for plotting
    sentiment_values = {
        "POSITIVE": 1,
        "NEGATIVE": -1,
        "NEUTRAL": 0,
        "Positive": 1,
        "Negative": -1,
        "Neutral": 0,
    }

    # Define colors for sentiments
    sentiment_colors = {
        "POSITIVE": "#2E8B57",
        "NEGATIVE": "#DC143C",
        "NEUTRAL": "#C0C0C0",
        "Positive": "#2E8B57",
        "Negative": "#DC143C",
        "Neutral": "#C0C0C0",
    }

    # Add sentiment points
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        sentiment = row[sentiment_col]
        sentiment_value = sentiment_values.get(sentiment, 0)
        color = sentiment_colors.get(sentiment, "#C0C0C0")

        # Create hover text
        hover_text = f"Tweet {i+1}<br>"
        if "text" in row:
            hover_text += f"Text: {row['text'][:100]}...<br>"
        hover_text += f"Sentiment: {sentiment}<br>"
        if "datetime" in row and pd.notna(row["datetime"]):
            hover_text += f"Time: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
        if "engagement" in row and pd.notna(row["engagement"]):
            hover_text += f"Engagement: {row['engagement']}"

        fig.add_trace(
            go.Scatter(
                x=[row["datetime"]],
                y=[sentiment_value],
                mode="markers",
                marker={
                    "size": 12,
                    "color": color,
                    "opacity": 0.7,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate=hover_text + "<extra></extra>",
                name=f"Tweet {i+1}",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Sentiment Stream Over Time",
        xaxis_title="Time",
        yaxis_title="Sentiment",
        title_x=0.5,
        height=500,
        hovermode="closest",
        yaxis={
            "tickmode": "array",
            "tickvals": [-1, 0, 1],
            "ticktext": ["Negative", "Neutral", "Positive"],
        },
    )

    return fig


def create_emotion_stream(df: pd.DataFrame) -> go.Figure:
    """
    Create emotion stream showing emotion changes over time

    Args:
        df: DataFrame with tweet data

    Returns:
        Plotly figure
    """
    if (
        df is None
        or df.empty
        or "datetime" not in df.columns
        or "primary_emotion" not in df.columns
    ):
        fig = go.Figure()
        fig.add_annotation(
            text="No emotion or temporal data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Sort by datetime
    df_sorted = df.sort_values("datetime")

    # Create emotion stream
    fig = go.Figure()

    # Define emotion colors
    emotion_colors = {
        "joy": "#FFD700",
        "excitement": "#FF6B6B",
        "gratitude": "#4ECDC4",
        "love": "#FF69B4",
        "optimism": "#98FB98",
        "admiration": "#87CEEB",
        "amusement": "#DDA0DD",
        "approval": "#90EE90",
        "caring": "#F0E68C",
        "curiosity": "#FFA07A",
        "desire": "#FF6347",
        "disappointment": "#D3D3D3",
        "disapproval": "#A9A9A9",
        "disgust": "#8B4513",
        "embarrassment": "#CD853F",
        "fear": "#800080",
        "grief": "#2F4F4F",
        "nervousness": "#FF8C00",
        "neutral": "#C0C0C0",
        "anger": "#DC143C",
        "annoyance": "#B22222",
        "confusion": "#4682B4",
        "sadness": "#4169E1",
        "surprise": "#FF1493",
        "pride": "#32CD32",
        "relief": "#00CED1",
    }

    # Add emotion points
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        emotion = row["primary_emotion"]
        color = emotion_colors.get(emotion, "#C0C0C0")

        # Create hover text
        hover_text = f"Tweet {i+1}<br>"
        if "text" in row:
            hover_text += f"Text: {row['text'][:100]}...<br>"
        hover_text += f"Emotion: {emotion}<br>"
        if "datetime" in row and pd.notna(row["datetime"]):
            hover_text += f"Time: {row['datetime'].strftime('%Y-%m-%d %H:%M:%S')}<br>"
        if "engagement" in row and pd.notna(row["engagement"]):
            hover_text += f"Engagement: {row['engagement']}"

        fig.add_trace(
            go.Scatter(
                x=[row["datetime"]],
                y=[i],
                mode="markers",
                marker={
                    "size": 12,
                    "color": color,
                    "opacity": 0.7,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate=hover_text + "<extra></extra>",
                name=f"Tweet {i+1}",
                showlegend=False,
            )
        )

    fig.update_layout(
        title="Emotion Stream Over Time",
        xaxis_title="Time",
        yaxis_title="Tweet Index",
        title_x=0.5,
        height=500,
        hovermode="closest",
    )

    return fig


def create_interactive_tweet_feed(df: pd.DataFrame, max_tweets: int = 20) -> None:
    """
    Create interactive tweet feed with sentiment/emotion tags

    Args:
        df: DataFrame with tweet data
        max_tweets: Maximum number of tweets to display
    """
    if df is None or df.empty:
        st.warning("No tweet data available")
        return

    # Sort by datetime (most recent first)
    if "datetime" in df.columns:
        df_sorted = df.sort_values("datetime", ascending=False).head(max_tweets)
    else:
        df_sorted = df.head(max_tweets)

    st.subheader("📱 Interactive Tweet Feed")

    # Create columns for tweet display
    for i, (_idx, row) in enumerate(df_sorted.iterrows()):
        with st.container():
            # Create columns for tweet layout
            col1, col2 = st.columns([3, 1])

            with col1:
                # Tweet content
                st.markdown(f"**Tweet {i + 1}**")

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
