"""
Geographic visualization components using Folium and Pydeck
"""

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

try:
    import folium

    # plugins not used in current implementation

    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False

try:
    import pydeck as pdk

    PYDECK_AVAILABLE = True
except ImportError:
    PYDECK_AVAILABLE = False


def create_folium_sentiment_map(df: pd.DataFrame) -> Optional[folium.Map]:
    """
    Create interactive Folium map with sentiment heatmap

    Args:
        df: DataFrame with geographic and sentiment data

    Returns:
        Folium map object or None if Folium not available
    """
    if not FOLIUM_AVAILABLE:
        st.warning("Folium not available. Install with: pip install folium")
        return None

    if df is None or df.empty:
        return None

    # Check for geographic data
    has_geo_data = "geo" in df.columns and df["geo"].notna().any()
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_geo_data and not has_place_data:
        return None

    # Check for sentiment data
    sentiment_col = None
    if "sentiment_label" in df.columns:
        sentiment_col = "sentiment_label"
    elif "sentiment" in df.columns:
        sentiment_col = "sentiment"

    if sentiment_col is None:
        return None

    # Create base map
    m = folium.Map(
        location=[20, 0], zoom_start=2, tiles="OpenStreetMap"  # Center of world
    )

    # Add sentiment markers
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

        # Add markers for each place
        for place, score in sentiment_scores.items():
            if place and pd.notna(place):
                # Generate random coordinates for visualization
                # In a real implementation, you would use actual coordinates
                lat = np.random.uniform(-60, 60)
                lon = np.random.uniform(-180, 180)

                # Determine color based on sentiment score
                if score > 0.1:
                    color = "green"
                elif score < -0.1:
                    color = "red"
                else:
                    color = "gray"

                # Add marker
                folium.Marker(
                    [lat, lon],
                    popup=f"{place}<br>Sentiment Score: {score:.3f}",
                    tooltip=place,
                    icon=folium.Icon(color=color),
                ).add_to(m)

    return m


def create_pydeck_sentiment_map(df: pd.DataFrame) -> Optional[pdk.Deck]:
    """
    Create Pydeck map with sentiment visualization

    Args:
        df: DataFrame with geographic and sentiment data

    Returns:
        Pydeck deck object or None if Pydeck not available
    """
    if not PYDECK_AVAILABLE:
        st.warning("Pydeck not available. Install with: pip install pydeck")
        return None

    if df is None or df.empty:
        return None

    # Check for geographic data
    has_geo_data = "geo" in df.columns and df["geo"].notna().any()
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_geo_data and not has_place_data:
        return None

    # Check for sentiment data
    sentiment_col = None
    if "sentiment_label" in df.columns:
        sentiment_col = "sentiment_label"
    elif "sentiment" in df.columns:
        sentiment_col = "sentiment"

    if sentiment_col is None:
        return None

    # Prepare data for Pydeck
    map_data = []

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

        # Create data points
        for place, score in sentiment_scores.items():
            if place and pd.notna(place):
                # Generate random coordinates for visualization
                # In a real implementation, you would use actual coordinates
                lat = np.random.uniform(-60, 60)
                lon = np.random.uniform(-180, 180)

                # Determine color based on sentiment score
                if score > 0.1:
                    color = [0, 255, 0, 200]  # Green
                elif score < -0.1:
                    color = [255, 0, 0, 200]  # Red
                else:
                    color = [128, 128, 128, 200]  # Gray

                map_data.append(
                    {
                        "lat": lat,
                        "lon": lon,
                        "place": place,
                        "sentiment_score": score,
                        "color": color,
                    }
                )

    if not map_data:
        return None

    # Create Pydeck deck
    deck = pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v9",
        initial_view_state=pdk.ViewState(
            latitude=20,
            longitude=0,
            zoom=2,
            pitch=0,
        ),
        layers=[
            pdk.Layer(
                "ScatterplotLayer",
                data=map_data,
                get_position="[lon, lat]",
                get_color="color",
                get_radius=20000,
                pickable=True,
            ),
        ],
        tooltip={
            "html": "<b>{place}</b><br>Sentiment Score: {sentiment_score:.3f}",
            "style": {"backgroundColor": "steelblue", "color": "white"},
        },
    )

    return deck


def create_plotly_geo_map(df: pd.DataFrame) -> go.Figure:
    """
    Create Plotly geographic map with sentiment visualization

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

    # Create scatter plot on world map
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

        # Create data points
        places = list(sentiment_scores.keys())
        scores = list(sentiment_scores.values())

        # Generate random coordinates for visualization
        # In a real implementation, you would use actual coordinates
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
            title="Geographic Sentiment Distribution",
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


def create_sentiment_heatmap_map(df: pd.DataFrame) -> go.Figure:
    """
    Create sentiment heatmap on geographic map

    Args:
        df: DataFrame with geographic and sentiment data

    Returns:
        Plotly figure
    """
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available for heatmap visualization",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Check for geographic data
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_place_data:
        fig = go.Figure()
        fig.add_annotation(
            text="No geographic data available for heatmap visualization",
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
            text="No sentiment data available for heatmap visualization",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Group by place and sentiment
    geo_sentiment = df.groupby(["place", sentiment_col]).size().unstack(fill_value=0)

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

    # Create data points for heatmap
    places = list(sentiment_scores.keys())
    scores = list(sentiment_scores.values())

    # Generate random coordinates for visualization
    # In a real implementation, you would use actual coordinates
    np.random.seed(42)  # For reproducible results
    lats = np.random.uniform(-60, 60, len(places))
    lons = np.random.uniform(-180, 180, len(places))

    # Create heatmap
    fig = go.Figure(
        data=go.Densitymapbox(
            lat=lats,
            lon=lons,
            z=scores,
            radius=20,
            colorscale="RdYlGn",
            zmin=-1,
            zmax=1,
            hovertemplate="Sentiment Score: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Sentiment Heatmap",
        mapbox={"style": "open-street-map", "center": {"lat": 20, "lon": 0}, "zoom": 2},
        height=600,
    )

    return fig


def create_geographic_distribution_chart(df: pd.DataFrame) -> go.Figure:
    """
    Create geographic distribution chart showing tweet distribution by region

    Args:
        df: DataFrame with geographic data

    Returns:
        Plotly figure
    """
    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available for geographic distribution",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Check for geographic data
    has_place_data = "place" in df.columns and df["place"].notna().any()

    if not has_place_data:
        fig = go.Figure()
        fig.add_annotation(
            text="No geographic data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    # Count tweets by place
    place_counts = df["place"].value_counts().head(20)

    # Create bar chart
    fig = go.Figure(
        data=[
            go.Bar(
                x=place_counts.values,
                y=place_counts.index,
                orientation="h",
                marker={"color": "steelblue"},
                text=place_counts.values,
                textposition="outside",
            )
        ]
    )

    fig.update_layout(
        title="Geographic Distribution of Tweets",
        xaxis_title="Number of Tweets",
        yaxis_title="Location",
        title_x=0.5,
        height=600,
    )

    return fig
