"""
Advanced filtering components for the Streamlit dashboard
"""

import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Add the project root to the Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from app.preprocessing import (
    DateRangeFilter,
    GeographicFilter,
    LanguageFilter,
    RealTimeFilterPipeline,
)


def create_advanced_filters_sidebar() -> Dict[str, Any]:
    """Create advanced filtering controls in sidebar"""

    st.sidebar.markdown("---")
    st.sidebar.subheader("🔧 Advanced Filters")

    # Initialize filter pipeline
    if "filter_pipeline" not in st.session_state:
        st.session_state.filter_pipeline = RealTimeFilterPipeline()

    filter_pipeline = st.session_state.filter_pipeline

    # Geographic Filter
    st.sidebar.markdown("### 🌍 Geographic Filter")
    geo_filter = GeographicFilter()
    available_regions = geo_filter.get_available_regions()

    selected_region = st.sidebar.selectbox(
        "Select Region",
        options=list(available_regions.keys()),
        format_func=lambda x: available_regions[x],
        index=0,
        help="Filter tweets by geographic region",
    )

    # Show region info
    if selected_region != "worldwide":
        region_info = geo_filter.regions[selected_region]
        with st.sidebar.expander(f"ℹ️ {region_info['name']} Info"):
            if region_info["bbox"]:
                bbox = region_info["bbox"]
                st.write("**Bounding Box:**")
                st.write(f"North: {bbox['north']}°")
                st.write(f"South: {bbox['south']}°")
                st.write(f"East: {bbox['east']}°")
                st.write(f"West: {bbox['west']}°")
            if region_info["countries"]:
                st.write(f"**Countries:** {', '.join(region_info['countries'])}")

    # Date Range Filter
    st.sidebar.markdown("### 📅 Date Range Filter")

    # Preset date ranges
    date_filter = DateRangeFilter()
    preset_ranges = date_filter.get_preset_ranges()

    use_preset = st.sidebar.checkbox("Use Preset Range", value=False)

    if use_preset:
        selected_preset = st.sidebar.selectbox(
            "Preset Range",
            options=list(preset_ranges.keys()),
            format_func=lambda x: preset_ranges[x],
            help="Select a preset date range",
        )
        start_date = None
        end_date = None
    else:
        selected_preset = None
        # Custom date range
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

    # Language Filter
    st.sidebar.markdown("### 🗣️ Language Filter")
    lang_filter = LanguageFilter()
    supported_languages = lang_filter.get_supported_languages()

    # Multi-select for languages
    selected_languages = st.sidebar.multiselect(
        "Select Languages",
        options=list(supported_languages.keys()),
        default=["en"],  # English by default
        format_func=lambda x: f"{x} - {supported_languages[x]}",
        help="Select languages to include in analysis",
    )

    # Content Filters
    st.sidebar.markdown("### 📝 Content Filters")

    # Engagement filter
    min_engagement = st.sidebar.slider(
        "Minimum Engagement",
        min_value=0,
        max_value=1000,
        value=0,
        step=10,
        help="Minimum total engagement (likes + retweets + replies)",
    )

    # Tweet length filters
    col1, col2 = st.sidebar.columns(2)
    with col1:
        min_length = st.slider(
            "Min Length",
            min_value=0,
            max_value=280,
            value=0,
            help="Minimum tweet length",
        )
    with col2:
        max_length = st.slider(
            "Max Length",
            min_value=0,
            max_value=280,
            value=280,
            help="Maximum tweet length",
        )

    # Real-time filtering toggle
    st.sidebar.markdown("### ⚡ Real-time Filtering")
    enable_realtime = st.sidebar.checkbox(
        "Enable Real-time Filtering",
        value=True,
        help="Apply filters automatically as data changes",
    )

    # Filter statistics
    if st.sidebar.button("📊 Filter Statistics"):
        stats = filter_pipeline.get_filter_statistics()
        if stats:
            st.sidebar.success("Filter statistics updated!")
        else:
            st.sidebar.info("No filter history available")

    # Clear filter history
    if st.sidebar.button("🗑️ Clear History"):
        filter_pipeline.clear_history()
        st.sidebar.success("Filter history cleared!")

    return {
        "region": selected_region,
        "start_date": start_date,
        "end_date": end_date,
        "preset_date": selected_preset,
        "languages": selected_languages,
        "min_engagement": min_engagement,
        "min_length": min_length,
        "max_length": max_length,
        "enable_realtime": enable_realtime,
    }


def create_filter_summary(filters: Dict[str, Any]) -> None:
    """Create a summary of applied filters"""

    st.subheader("🔍 Applied Filters")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Geographic:**")
        geo_filter = GeographicFilter()
        region_name = geo_filter.regions[filters["region"]]["name"]
        st.write(f"🌍 {region_name}")

        st.markdown("**Date Range:**")
        if filters["preset_date"]:
            date_filter = DateRangeFilter()
            preset_name = date_filter.preset_ranges[filters["preset_date"]]["name"]
            st.write(f"📅 {preset_name}")
        elif filters["start_date"] or filters["end_date"]:
            start_str = (
                filters["start_date"].strftime("%Y-%m-%d")
                if filters["start_date"]
                else "Any"
            )
            end_str = (
                filters["end_date"].strftime("%Y-%m-%d")
                if filters["end_date"]
                else "Any"
            )
            st.write(f"📅 {start_str} to {end_str}")
        else:
            st.write("📅 No date filter")

    with col2:
        st.markdown("**Languages:**")
        if filters["languages"]:
            lang_filter = LanguageFilter()
            lang_names = [
                f"{lang} - {lang_filter.supported_languages[lang]}"
                for lang in filters["languages"]
            ]
            for lang_name in lang_names:
                st.write(f"🗣️ {lang_name}")
        else:
            st.write("🗣️ All languages")

        st.markdown("**Engagement:**")
        st.write(f"📊 Min: {filters['min_engagement']}")

    with col3:
        st.markdown("**Content:**")
        st.write(f"📝 Length: {filters['min_length']}-{filters['max_length']} chars")

        st.markdown("**Real-time:**")
        status = "✅ Enabled" if filters["enable_realtime"] else "❌ Disabled"
        st.write(f"⚡ {status}")


def create_geographic_visualization(df: pd.DataFrame, region: str) -> go.Figure:
    """Create geographic visualization"""

    geo_filter = GeographicFilter()

    if region == "worldwide":
        # Create a world map
        fig = go.Figure()

        # Add world map
        fig.add_trace(
            go.Scattergeo(
                mode="markers",
                lon=[0],
                lat=[0],
                marker={"size": 1, "color": "rgba(0,0,0,0)"},
                showlegend=False,
            )
        )

        fig.update_layout(
            title="Worldwide Tweet Distribution",
            geo={
                "projection_type": "natural earth",
                "showland": True,
                "landcolor": "lightgray",
                "showocean": True,
                "oceancolor": "lightblue",
            },
            height=400,
        )

        return fig

    else:
        # Create regional map
        region_info = geo_filter.regions[region]

        if region_info["bbox"]:
            bbox = region_info["bbox"]

            # Create a simple regional visualization
            fig = go.Figure()

            # Add bounding box
            fig.add_trace(
                go.Scatter(
                    x=[
                        bbox["west"],
                        bbox["east"],
                        bbox["east"],
                        bbox["west"],
                        bbox["west"],
                    ],
                    y=[
                        bbox["south"],
                        bbox["south"],
                        bbox["north"],
                        bbox["north"],
                        bbox["south"],
                    ],
                    mode="lines",
                    line={"color": "red", "width": 2},
                    name="Region Boundary",
                )
            )

            fig.update_layout(
                title=f"{region_info['name']} Region",
                xaxis_title="Longitude",
                yaxis_title="Latitude",
                height=400,
            )

            return fig

    # Fallback: simple text visualization
    fig = go.Figure()
    fig.add_annotation(
        text=f"Geographic visualization for {region_info['name']}",
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 16},
    )
    fig.update_layout(title=f"{region_info['name']} Region", height=400)

    return fig


def create_date_range_visualization(df: pd.DataFrame) -> go.Figure:
    """Create date range visualization"""

    if df is None or df.empty or "datetime" not in df.columns:
        fig = go.Figure()
        fig.add_annotation(
            text="No date data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    try:
        # Group by date and count tweets
        daily_counts = df.groupby(df["datetime"].dt.date).size().reset_index()
        daily_counts.columns = ["date", "count"]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=daily_counts["date"],
                y=daily_counts["count"],
                mode="lines+markers",
                line={"color": "#1f77b4", "width": 3},
                marker={"size": 8},
                name="Tweets per Day",
            )
        )

        fig.update_layout(
            title="Tweet Distribution Over Time",
            xaxis_title="Date",
            yaxis_title="Number of Tweets",
            height=400,
            showlegend=True,
        )

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating date visualization: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_language_distribution(df: pd.DataFrame) -> go.Figure:
    """Create language distribution visualization"""

    if df is None or df.empty:
        fig = go.Figure()
        fig.add_annotation(
            text="No data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig

    try:
        # Get language counts
        if "lang" in df.columns:
            lang_counts = df["lang"].value_counts()
        elif "language" in df.columns:
            lang_counts = df["language"].value_counts()
        else:
            fig = go.Figure()
            fig.add_annotation(
                text="No language data available",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 16},
            )
            return fig

        # Create pie chart
        fig = go.Figure(
            data=[
                go.Pie(
                    labels=lang_counts.index,
                    values=lang_counts.values,
                    hole=0.3,
                    textinfo="label+percent",
                )
            ]
        )

        fig.update_layout(title="Language Distribution", height=400, showlegend=True)

        return fig

    except Exception as e:
        fig = go.Figure()
        fig.add_annotation(
            text=f"Error creating language visualization: {e}",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font={"size": 16},
        )
        return fig


def create_filter_statistics_dashboard() -> None:
    """Create filter statistics dashboard"""

    if "filter_pipeline" not in st.session_state:
        st.warning("No filter pipeline available")
        return

    filter_pipeline = st.session_state.filter_pipeline
    stats = filter_pipeline.get_filter_statistics()

    if not stats:
        st.info("No filter statistics available yet")
        return

    st.subheader("📊 Filter Statistics")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Filters Applied", stats["total_filters_applied"])

    with col2:
        st.metric("Average Reduction", f"{stats['average_reduction_percentage']:.1f}%")

    with col3:
        if stats["last_filter_timestamp"]:
            st.metric(
                "Last Filter", stats["last_filter_timestamp"].strftime("%H:%M:%S")
            )

    # Most common regions
    if stats["most_common_regions"]:
        st.subheader("🌍 Most Common Regions")

        regions_df = pd.DataFrame(
            list(stats["most_common_regions"].items()), columns=["Region", "Count"]
        )

        fig = go.Figure(
            data=[
                go.Bar(
                    x=regions_df["Region"],
                    y=regions_df["Count"],
                    marker={"color": "rgba(50, 171, 90, 0.6)"},
                )
            ]
        )

        fig.update_layout(
            title="Most Frequently Used Regions",
            xaxis_title="Region",
            yaxis_title="Filter Count",
            height=300,
        )

        st.plotly_chart(fig, use_container_width=True)


def create_filter_preview(df: pd.DataFrame, filters: Dict[str, Any]) -> None:
    """Create a preview of how filters will affect the data"""

    if df is None or df.empty:
        st.warning("No data available for filter preview")
        return

    st.subheader("👁️ Filter Preview")

    # Calculate preview statistics
    original_count = len(df)

    # Apply filters to get preview
    filter_pipeline = st.session_state.get("filter_pipeline", RealTimeFilterPipeline())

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

    preview_df = filter_pipeline.apply_filters(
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

    filtered_count = len(preview_df)
    reduction_percentage = (
        ((original_count - filtered_count) / original_count * 100)
        if original_count > 0
        else 0
    )

    # Display preview metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Original Tweets", original_count)

    with col2:
        st.metric("Filtered Tweets", filtered_count)

    with col3:
        st.metric("Reduction", f"{reduction_percentage:.1f}%")

    # Show sample of filtered data
    if not preview_df.empty:
        with st.expander("📋 Preview Filtered Data"):
            st.dataframe(
                preview_df[["text", "datetime", "lang", "engagement"]].head(10)
            )
    else:
        st.warning("No tweets match the current filter criteria")
