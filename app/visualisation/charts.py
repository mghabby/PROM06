"""
Advanced visualization components for the dashboard
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))


def create_emotion_distribution_chart(
    df: pd.DataFrame, chart_type: str = "bar"
) -> go.Figure:
    """
    Create emotion distribution chart (bar or pie)

    Args:
        df: DataFrame with emotion data
        chart_type: "bar" or "pie"

    Returns:
        Plotly figure
    """
    if df is None or df.empty or "primary_emotion" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No emotion data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Count emotions
    emotion_counts = df["primary_emotion"].value_counts()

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

    if chart_type == "pie":
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=emotion_counts.index,
                    values=emotion_counts.values,
                    hole=0.3,
                    textinfo="label+percent",
                    textposition="outside",
                    marker={
                        "colors": [
                            emotion_colors.get(emotion, "#C0C0C0")
                            for emotion in emotion_counts.index
                        ]
                    },
                )
            ]
        )
        fig.update_layout(title="Emotion Distribution", title_x=0.5, height=500)
    else:  # bar chart
        fig = go.Figure(
            data=[
                go.Bar(
                    x=emotion_counts.index,
                    y=emotion_counts.values,
                    marker={
                        "color": [
                            emotion_colors.get(emotion, "#C0C0C0")
                            for emotion in emotion_counts.index
                        ]
                    },
                    text=emotion_counts.values,
                    textposition="outside",
                )
            ]
        )
        fig.update_layout(
            title="Emotion Distribution",
            xaxis_title="Emotions",
            yaxis_title="Count",
            title_x=0.5,
            height=500,
            xaxis_tickangle=-45,
        )

    return fig


def create_sentiment_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create sentiment timeline chart showing sentiment over time

    Args:
        df: DataFrame with sentiment and datetime data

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

    # Group by date and sentiment
    df["date"] = df["datetime"].dt.date
    sentiment_timeline = (
        df.groupby(["date", sentiment_col]).size().unstack(fill_value=0)
    )

    # Define sentiment colors
    sentiment_colors = {
        "POSITIVE": "#2E8B57",
        "NEGATIVE": "#DC143C",
        "NEUTRAL": "#C0C0C0",
        "Positive": "#2E8B57",
        "Negative": "#DC143C",
        "Neutral": "#C0C0C0",
    }

    fig = go.Figure()

    # Add traces for each sentiment
    for sentiment in sentiment_timeline.columns:
        fig.add_trace(
            go.Scatter(
                x=sentiment_timeline.index,
                y=sentiment_timeline[sentiment],
                mode="lines+markers",
                name=sentiment,
                line={"color": sentiment_colors.get(sentiment, "#C0C0C0"), "width": 3},
                marker={"size": 8},
            )
        )

    fig.update_layout(
        title="Sentiment Timeline",
        xaxis_title="Date",
        yaxis_title="Number of Tweets",
        title_x=0.5,
        height=500,
        hovermode="x unified",
    )

    return fig


def create_geographic_sentiment_map(df: pd.DataFrame) -> go.Figure:
    """
    Create geographic map with sentiment heatmap

    Args:
        df: DataFrame with geographic and sentiment data

    Returns:
        Plotly figure
    """
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available for map visualization",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Check for geographic data
    has_geo_data = "geo" in df.columns and df["geo"].notna().any()
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_geo_data and not has_place_data:
        fig = go.Figure()
        fig.add_annotation(
            text="No geographic data available for map visualization",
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
            text="No sentiment data available for map visualization",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Create a simple scatter plot as placeholder for map
    # In a real implementation, you would use Folium or Pydeck for actual maps

    if has_place_data:
        # Group by place and sentiment
        geo_sentiment = (
            df.groupby(["place", sentiment_col]).size().unstack(fill_value=0)
        )

        # Calculate sentiment scores for each place
        sentiment_scores = {}
        for place in geo_sentiment.index:
            if place and pd.notna(place):
                pos_count = (
                    geo_sentiment.loc[place, "POSITIVE"]
                    if "POSITIVE" in geo_sentiment.columns
                    else 0
                )
                neg_count = (
                    geo_sentiment.loc[place, "NEGATIVE"]
                    if "NEGATIVE" in geo_sentiment.columns
                    else 0
                )
                total_count = pos_count + neg_count

                if total_count > 0:
                    sentiment_scores[place] = (pos_count - neg_count) / total_count
                else:
                    sentiment_scores[place] = 0

        # Create scatter plot with sentiment colors
        places = list(sentiment_scores.keys())
        scores = list(sentiment_scores.values())

        # Generate random coordinates for visualization (in real implementation, use actual coordinates)
        np.random.seed(42)  # For reproducible results
        lats = np.random.uniform(-60, 60, len(places))
        lons = np.random.uniform(-180, 180, len(places))

        # Define colors based on sentiment scores
        colors = []
        for score in scores:
            if score > 0.1:
                colors.append("#2E8B57")  # Green for positive
            elif score < -0.1:
                colors.append("#DC143C")  # Red for negative
            else:
                colors.append("#C0C0C0")  # Gray for neutral

        fig = go.Figure(
            data=go.Scattergeo(
                lon=lons,
                lat=lats,
                text=places,
                mode="markers",
                marker={
                    "size": 20,
                    "color": colors,
                    "opacity": 0.7,
                    "line": {"width": 1, "color": "black"},
                },
                hovertemplate="<b>%{text}</b><br>"
                + "Sentiment Score: %{customdata:.3f}<br>"
                + "<extra></extra>",
                customdata=scores,
            )
        )

        fig.update_layout(
            title="Geographic Sentiment Heatmap",
            geo={
                "projection_type": "equirectangular",
                "showland": True,
                "landcolor": "lightgray",
                "showocean": True,
                "oceancolor": "lightblue",
                "showlakes": True,
                "lakecolor": "lightblue",
                "showrivers": True,
                "rivercolor": "lightblue",
            },
            height=600,
        )
    else:
        fig = go.Figure()
        fig.add_annotation(
            text="No place data available for map visualization",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )

    return fig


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


def create_sentiment_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Create sentiment heatmap showing sentiment distribution by time and other dimensions

    Args:
        df: DataFrame with sentiment and temporal data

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

    # Create time-based heatmap
    df["hour"] = df["datetime"].dt.hour
    df["day"] = df["datetime"].dt.day_name()

    # Create pivot table for heatmap
    heatmap_data = (
        df.groupby(["day", "hour", sentiment_col]).size().unstack(fill_value=0)
    )

    # Calculate sentiment scores for each time slot
    sentiment_scores = {}
    for day in heatmap_data.index.get_level_values(0).unique():
        for hour in heatmap_data.index.get_level_values(1).unique():
            try:
                pos_count = (
                    heatmap_data.loc[(day, hour), "POSITIVE"]
                    if "POSITIVE" in heatmap_data.columns
                    else 0
                )
                neg_count = (
                    heatmap_data.loc[(day, hour), "NEGATIVE"]
                    if "NEGATIVE" in heatmap_data.columns
                    else 0
                )
                total_count = pos_count + neg_count

                if total_count > 0:
                    sentiment_scores[(day, hour)] = (
                        pos_count - neg_count
                    ) / total_count
                else:
                    sentiment_scores[(day, hour)] = 0
            except KeyError:
                sentiment_scores[(day, hour)] = 0

    # Create heatmap
    days = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    hours = list(range(24))

    z_data = []
    for day in days:
        row = []
        for hour in hours:
            row.append(sentiment_scores.get((day, hour), 0))
        z_data.append(row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_data,
            x=hours,
            y=days,
            colorscale="RdYlGn",
            zmin=-1,
            zmax=1,
            hovertemplate="Day: %{y}<br>Hour: %{x}<br>Sentiment Score: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Sentiment Heatmap by Day and Hour",
        xaxis_title="Hour of Day",
        yaxis_title="Day of Week",
        title_x=0.5,
        height=500,
    )

    return fig


def create_engagement_analysis_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create engagement analysis chart showing relationship between sentiment and engagement

    Args:
        df: DataFrame with sentiment and engagement data

    Returns:
        Plotly figure
    """
    if df is None or df.empty or "engagement" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No engagement data available",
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

    # Create box plot for engagement by sentiment
    sentiments = df[sentiment_col].unique()

    fig = go.Figure()

    for sentiment in sentiments:
        sentiment_data = df[df[sentiment_col] == sentiment]["engagement"]
        fig.add_trace(
            go.Box(
                y=sentiment_data,
                name=sentiment,
                boxpoints="outliers",
                jitter=0.3,
                pointpos=-1.8,
            )
        )

    fig.update_layout(
        title="Engagement Analysis by Sentiment",
        xaxis_title="Sentiment",
        yaxis_title="Engagement",
        title_x=0.5,
        height=500,
    )

    return fig


def create_emotion_timeline_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create emotion timeline chart showing emotions over time

    Args:
        df: DataFrame with emotion and datetime data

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

    # Group by date and emotion
    df["date"] = df["datetime"].dt.date
    emotion_timeline = (
        df.groupby(["date", "primary_emotion"]).size().unstack(fill_value=0)
    )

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

    fig = go.Figure()

    # Add traces for each emotion
    for emotion in emotion_timeline.columns:
        fig.add_trace(
            go.Scatter(
                x=emotion_timeline.index,
                y=emotion_timeline[emotion],
                mode="lines+markers",
                name=emotion,
                line={"color": emotion_colors.get(emotion, "#C0C0C0"), "width": 3},
                marker={"size": 8},
            )
        )

    fig.update_layout(
        title="Emotion Timeline",
        xaxis_title="Date",
        yaxis_title="Number of Tweets",
        title_x=0.5,
        height=500,
        hovermode="x unified",
    )

    return fig
