"""
CRAWL UI Components
Design system components following CRAWL specifications
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime
import traceback
import logging
from app.ui.html import render_html
from app.ui.theme import (
    EMOTION_COLORS, SENTIMENT_COLORS, DESIGN_TOKENS,
    create_emotion_chip, create_sentiment_indicator, create_loading_skeleton
)

logger = logging.getLogger(__name__)

def safe_section(render_fn: Callable, section_name: str):
    """Error boundary wrapper for UI sections"""
    try:
        render_fn()
    except Exception as e:
        logger.exception("Section failed: %s", section_name)
        render_html(f"""
        <div style="border:1px solid #B91C1C44;background:#7F1D1D22;color:#FCA5A5;
                    padding:12px;border-radius:10px;margin-bottom:12px;">
          <div style="font-weight:700;margin-bottom:8px;">{section_name} had a problem</div>
          <div style="font-size:14px;">{str(e)}</div>
        </div>
        """)

def _safe_extract_labels_counts(data: Any, default_labels: List[str] = None) -> Tuple[List[str], List[float]]:
    """Safely extract labels and counts from various data types"""
    if data is None:
        return (default_labels or []), []
    
    # Handle pandas Series
    if hasattr(data, 'index') and hasattr(data, 'values'):
        labels = [str(i) for i in data.index]
        counts = [float(v) for v in data.values]
        return labels, counts
    
    # Handle dict
    if hasattr(data, 'keys') and hasattr(data, 'values'):
        labels = list(data.keys())
        counts = [float(v) for v in data.values()]
        return labels, counts
    
    # Handle list or array
    if isinstance(data, (list, tuple)):
        if default_labels and len(default_labels) == len(data):
            return default_labels, [float(v) for v in data]
        else:
            return [str(i) for i in range(len(data))], [float(v) for v in data]
    
    # Fallback
    try:
        labels = [str(i) for i in range(len(data))]
        counts = [float(v) for v in data]
        return labels, counts
    except:
        return (default_labels or []), []

def create_metric_card(title: str, value: str, subtitle: str = "", trend: str = "") -> None:
    """Create a CRAWL-style metric card"""
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"**{title}**")
        st.markdown(f"# {value}")
        if subtitle:
            st.markdown(f"*{subtitle}*")
    
    with col2:
        if trend:
            st.markdown(f"📈 {trend}")

def create_sentiment_bar_chart(sentiment_data: Any, title: str = "Sentiment Distribution") -> go.Figure:
    """Create sentiment bar chart with CRAWL colors"""
    
    # Safely extract labels and counts
    sentiments, counts = _safe_extract_labels_counts(
        sentiment_data, 
        default_labels=["negative", "neutral", "positive"]
    )
    
    colors = [SENTIMENT_COLORS.get(sentiment.lower(), SENTIMENT_COLORS["neutral"]) for sentiment in sentiments]
    
    fig = go.Figure(data=[go.Bar(
        x=sentiments,
        y=counts,
        marker_color=colors,
        text=counts,
        textposition='auto',
        hovertemplate='<b>%{x}</b><br>Count: %{y}<extra></extra>'
    )])
    
    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': DESIGN_TOKENS['text']}
        },
        font={'color': DESIGN_TOKENS['text']},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            showline=True,
            linecolor=DESIGN_TOKENS['border'],
            linewidth=1
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=DESIGN_TOKENS['border'],
            zeroline=False,
            showline=True,
            linecolor=DESIGN_TOKENS['border'],
            linewidth=1
        ),
        margin=dict(l=20, r=20, t=60, b=20),
        height=400
    )
    
    return fig

def create_emotion_donut_chart(emotion_data: Any, title: str = "Emotion Distribution") -> go.Figure:
    """Create emotion donut chart with CRAWL colors"""
    
    # Safely extract labels and counts
    emotions, counts = _safe_extract_labels_counts(
        emotion_data,
        default_labels=["joy", "anger", "sadness", "fear", "surprise", "neutral"]
    )
    
    colors = [EMOTION_COLORS.get(emotion.lower(), EMOTION_COLORS["neutral"]) for emotion in emotions]
    
    fig = go.Figure(data=[go.Pie(
        labels=emotions,
        values=counts,
        hole=0.6,
        marker_colors=colors,
        textinfo='label+percent',
        textposition='auto',
        hovertemplate='<b>%{label}</b><br>Count: %{value}<br>Percentage: %{percent}<extra></extra>'
    )])
    
    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': DESIGN_TOKENS['text']}
        },
        font={'color': DESIGN_TOKENS['text']},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.01
        )
    )
    
    return fig

def create_emotion_trend_chart(df: pd.DataFrame, title: str = "Emotion Trend Over Time") -> go.Figure:
    """Create emotion trend chart over time"""
    
    if df.empty or "created_at" not in df.columns or "emotion" not in df.columns:
        return go.Figure()
    
    # Resample to hourly frequency
    df_resampled = df.set_index("created_at").resample("H")["emotion"].value_counts().unstack(fill_value=0)
    
    fig = go.Figure()
    
    for emotion in df_resampled.columns:
        color = EMOTION_COLORS.get(emotion.lower(), EMOTION_COLORS["neutral"])
        fig.add_trace(go.Scatter(
            x=df_resampled.index,
            y=df_resampled[emotion],
            mode='lines+markers',
            name=emotion,
            line=dict(color=color, width=2),
            marker=dict(size=4),
            hovertemplate=f'<b>{emotion}</b><br>Time: %{{x}}<br>Count: %{{y}}<extra></extra>'
        ))
    
    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'xanchor': 'center',
            'font': {'size': 16, 'color': DESIGN_TOKENS['text']}
        },
        font={'color': DESIGN_TOKENS['text']},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(
            showgrid=True,
            gridcolor=DESIGN_TOKENS['border'],
            zeroline=False,
            showline=True,
            linecolor=DESIGN_TOKENS['border'],
            linewidth=1
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=DESIGN_TOKENS['border'],
            zeroline=False,
            showline=True,
            linecolor=DESIGN_TOKENS['border'],
            linewidth=1
        ),
        margin=dict(l=20, r=20, t=60, b=20),
        height=400,
        hovermode='x unified'
    )
    
    return fig

def create_tweet_card(tweet_data: Dict[str, Any]) -> None:
    """Create a CRAWL-style tweet card"""
    
    from html import escape
    
    emotion = tweet_data.get('emotion', 'neutral')
    sentiment = tweet_data.get('sentiment', 'neutral')
    
    # Format engagement metrics
    engagement = tweet_data.get('engagement', 0)
    likes = tweet_data.get('likes', 0)
    retweets = tweet_data.get('retweets', 0)
    replies = tweet_data.get('replies', 0)
    
    # Format timestamp
    created_at = tweet_data.get('created_at', '')
    if hasattr(created_at, 'strftime'):
        timestamp = created_at.strftime('%Y-%m-%d %H:%M')
    else:
        timestamp = str(created_at)
    
    # Escape tweet text to prevent XSS
    tweet_text = escape(tweet_data.get('text', ''))
    
    # Get colors for badges
    emotion_color = DESIGN_TOKENS['emotion_colors'].get(emotion.lower(), DESIGN_TOKENS['emotion_colors']['neutral'])
    sentiment_color = DESIGN_TOKENS['sentiment_colors'].get(sentiment.lower(), DESIGN_TOKENS['sentiment_colors']['neutral'])
    
    # Create the card with inline badge HTML
    render_html(f"""
    <div style="
        background-color: {DESIGN_TOKENS['surface']};
        border: 1px solid {DESIGN_TOKENS['border']};
        border-radius: {DESIGN_TOKENS['radius']};
        padding: {DESIGN_TOKENS['spacing']['md']};
        margin-bottom: {DESIGN_TOKENS['spacing']['sm']};
        box-shadow: {DESIGN_TOKENS['shadow']};
    ">
        <p style="
            color: {DESIGN_TOKENS['text']};
            font-size: {DESIGN_TOKENS['font']['sizes']['body']};
            margin-bottom: {DESIGN_TOKENS['spacing']['sm']};
            line-height: 1.5;
        ">{tweet_text}</p>
        
        <div style="
            display: flex;
            flex-wrap: wrap;
            gap: {DESIGN_TOKENS['spacing']['xs']};
            margin-bottom: {DESIGN_TOKENS['spacing']['sm']};
        ">
            <span style="
                background-color: {emotion_color};
                color: {DESIGN_TOKENS['bg']};
                padding: 4px 8px;
                border-radius: 9999px;
                font-size: {DESIGN_TOKENS['font']['sizes']['small']};
                font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
                margin-right: 4px;
            ">{emotion.capitalize()}</span>
            <span style="
                background-color: {sentiment_color};
                color: {DESIGN_TOKENS['bg']};
                padding: 4px 8px;
                border-radius: 9999px;
                font-size: {DESIGN_TOKENS['font']['sizes']['small']};
                font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
                margin-right: 4px;
            ">{sentiment.upper()}</span>
        </div>
        
        <div style="
            display: flex;
            justify-content: space-between;
            align-items: center;
            color: {DESIGN_TOKENS['muted']};
            font-size: {DESIGN_TOKENS['font']['sizes']['small']};
        ">
            <div>
                <span>❤️ {likes}</span>
                <span>🔄 {retweets}</span>
                <span>💬 {replies}</span>
                <span>📊 {engagement}</span>
            </div>
            <div>{timestamp}</div>
        </div>
    </div>
    """)

def create_empty_state(message: str, example_query: str) -> None:
    """Create a CRAWL-style empty state message"""
    
    render_html(f"""
    <div style="
        background-color: {DESIGN_TOKENS['surface']};
        border: 1px solid {DESIGN_TOKENS['border']};
        border-radius: {DESIGN_TOKENS['radius']};
        padding: {DESIGN_TOKENS['spacing']['xl']};
        text-align: center;
        margin: {DESIGN_TOKENS['spacing']['lg']} 0;
    ">
        <div style="
            font-size: {DESIGN_TOKENS['font']['sizes']['h3']};
            color: {DESIGN_TOKENS['text']};
            margin-bottom: {DESIGN_TOKENS['spacing']['md']};
        ">
            {message}
        </div>
        
        <div style="
            color: {DESIGN_TOKENS['muted']};
            font-size: {DESIGN_TOKENS['font']['sizes']['body']};
            margin-bottom: {DESIGN_TOKENS['spacing']['md']};
        ">
            Try searching for:
        </div>
        
        <div style="
            background-color: {DESIGN_TOKENS['primary']}20;
            color: {DESIGN_TOKENS['primary']};
            padding: {DESIGN_TOKENS['spacing']['sm']} {DESIGN_TOKENS['spacing']['md']};
            border-radius: {DESIGN_TOKENS['radius']};
            font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
            display: inline-block;
        ">
            {example_query}
        </div>
    </div>
    """)

def create_loading_state() -> None:
    """Create a CRAWL-style loading state"""
    
    render_html(f"""
    <div style="
        background-color: {DESIGN_TOKENS['surface']};
        border: 1px solid {DESIGN_TOKENS['border']};
        border-radius: {DESIGN_TOKENS['radius']};
        padding: {DESIGN_TOKENS['spacing']['lg']};
        margin: {DESIGN_TOKENS['spacing']['md']} 0;
    ">
        <div style="
            display: flex;
            align-items: center;
            justify-content: center;
            color: {DESIGN_TOKENS['primary']};
            font-size: {DESIGN_TOKENS['font']['sizes']['body']};
        ">
            <div style="
                width: 20px;
                height: 20px;
                border: 2px solid {DESIGN_TOKENS['primary']};
                border-top: 2px solid transparent;
                border-radius: 50%;
                animation: spin 1s linear infinite;
                margin-right: {DESIGN_TOKENS['spacing']['sm']};
            "></div>
            Loading tweets and analyzing emotions...
        </div>
    </div>
    
    <style>
    @keyframes spin {{
        0% {{ transform: rotate(0deg); }}
        100% {{ transform: rotate(360deg); }}
    }}
    </style>
    """)

def source_badge(kind: str):
    """Create truthful source badge showing data origin"""
    # kind in {"live", "cached_live", "demo"}
    if kind == "live":
        label, colour, icon = "Live Data", "#10B981", "🟢"
    elif kind == "cached_live":
        label, colour, icon = "Cached LIVE", "#F59E0B", "🟡"
    else:  # demo
        label, colour, icon = "Demo Data", "#3B82F6", "📊"
    
    render_html(f"""
    <div style="background:{colour}22;border:1px solid {colour}66;color:{colour};
                padding:6px 10px;border-radius:8px;display:inline-block;font-weight:600;">
      <span style="margin-right:6px">{icon}</span>{label}
    </div>
    """)

def create_status_badge(status: str, message: str) -> None:
    
    color_map = {
        "success": DESIGN_TOKENS['success'],
        "error": DESIGN_TOKENS['danger'],
        "warning": DESIGN_TOKENS['warn'],
        "info": DESIGN_TOKENS['info']
    }
    
    color = color_map.get(status.lower(), DESIGN_TOKENS['muted'])
    
    render_html(f"""
    <div style="
        background-color: {color}20;
        border: 1px solid {color};
        border-radius: {DESIGN_TOKENS['radius']};
        padding: {DESIGN_TOKENS['spacing']['sm']} {DESIGN_TOKENS['spacing']['md']};
        color: {color};
        margin: {DESIGN_TOKENS['spacing']['sm']} 0;
        font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
        font-size: {DESIGN_TOKENS['font']['sizes']['small']};
    ">
        {message}
    </div>
    """)

# Safe analytics helpers
def safe_avg_engagement(df: pd.DataFrame) -> float:
    """Safely compute average engagement"""
    return 0.0 if df.empty else float(df["engagement"].mean())

def safe_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Safely compute KPIs"""
    if df.empty:
        return dict(total=0, avg_eng=0.0, top_lang="en", latest="N/A")
    
    latest_ts = df["created_at"].max()
    top_lang = df["lang"].value_counts().idxmax() if "lang" in df.columns else "en"
    
    return dict(
        total=int(len(df)),
        avg_eng=float(df["engagement"].mean()) if "engagement" in df.columns else 0.0,
        top_lang=top_lang,
        latest=latest_ts.strftime("%H:%M") if pd.notna(latest_ts) else "N/A"
    )

# Stable distribution orders
SENT_ORDER = ["negative", "neutral", "positive"]
EMO_ORDER = ["anger", "fear", "joy", "sadness", "surprise", "neutral"]

def sentiment_distribution(df: pd.DataFrame) -> Dict[str, float]:
    """Safely compute sentiment distribution as dict with fixed order"""
    if df is None or df.empty or "sentiment" not in df.columns:
        return {k: 0.0 for k in SENT_ORDER}
    
    vc = df["sentiment"].value_counts().reindex(SENT_ORDER, fill_value=0)
    return vc.to_dict()

def emotion_distribution(df: pd.DataFrame) -> Dict[str, float]:
    """Safely compute emotion distribution as dict with fixed order"""
    if df is None or df.empty or "emotion" not in df.columns:
        return {k: 0.0 for k in EMO_ORDER}
    
    vc = df["emotion"].value_counts().reindex(EMO_ORDER, fill_value=0)
    return vc.to_dict()