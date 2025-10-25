"""
CRAWL UI Components
Design system components following CRAWL specifications
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Any, Optional
from app.ui.theme import (
    EMOTION_COLORS, SENTIMENT_COLORS, DESIGN_TOKENS,
    create_emotion_chip, create_sentiment_indicator, create_loading_skeleton
)

def create_metric_card(title: str, value: str, subtitle: str = "", trend: str = "") -> None:
    """Create a CRAWL-style metric card"""
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.markdown(f"**{title}**")
        st.markdown(f"# {value}")
        if subtitle:
            st.caption(subtitle)
    
    if trend:
        with col2:
            st.markdown(f"*{trend}*")

def create_emotion_donut_chart(emotion_data: Dict[str, int], title: str = "Emotion Distribution") -> go.Figure:
    """Create emotion donut chart with CRAWL colors"""
    
    # Sort emotions by count (descending) for consistent legend order
    sorted_emotions = sorted(emotion_data.items(), key=lambda x: x[1], reverse=True)
    emotions, counts = zip(*sorted_emotions) if sorted_emotions else ([], [])
    
    # Map emotions to CRAWL colors
    colors = [EMOTION_COLORS.get(emotion.lower(), EMOTION_COLORS["unknown"]) for emotion in emotions]
    
    fig = go.Figure(data=[go.Pie(
        labels=emotions,
        values=counts,
        hole=0.6,
        marker_colors=colors,
        textinfo='label+percent',
        textfont_size=12,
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
        paper_bgcolor='transparent',
        plot_bgcolor='transparent',
        showlegend=True,
        legend=dict(
            orientation="v",
            yanchor="middle",
            y=0.5,
            xanchor="left",
            x=1.01,
            font={'color': DESIGN_TOKENS['text']}
        ),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def create_sentiment_bar_chart(sentiment_data: Dict[str, int], title: str = "Sentiment Distribution") -> go.Figure:
    """Create sentiment bar chart with CRAWL colors"""
    
    sentiments = list(sentiment_data.keys())
    counts = list(sentiment_data.values())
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
        paper_bgcolor='transparent',
        plot_bgcolor='transparent',
        xaxis=dict(
            gridcolor=DESIGN_TOKENS['border'],
            color=DESIGN_TOKENS['muted']
        ),
        yaxis=dict(
            gridcolor=DESIGN_TOKENS['border'],
            color=DESIGN_TOKENS['muted']
        ),
        margin=dict(l=20, r=20, t=40, b=20)
    )
    
    return fig

def create_emotion_trend_chart(df: pd.DataFrame, title: str = "Emotion Trends Over Time") -> go.Figure:
    """Create emotion trend chart with CRAWL colors"""
    
    if df.empty or 'created_at' not in df.columns or 'emotion' not in df.columns:
        # Return empty chart
        fig = go.Figure()
        fig.update_layout(
            title=title,
            font={'color': DESIGN_TOKENS['text']},
            paper_bgcolor='transparent',
            plot_bgcolor='transparent'
        )
        return fig
    
    # Group by hour and emotion
    df['hour'] = pd.to_datetime(df['created_at']).dt.floor('H')
    emotion_counts = df.groupby(['hour', 'emotion']).size().unstack(fill_value=0)
    
    fig = go.Figure()
    
    # Add traces for each emotion
    for emotion in emotion_counts.columns:
        if emotion in EMOTION_COLORS:
            fig.add_trace(go.Scatter(
                x=emotion_counts.index,
                y=emotion_counts[emotion],
                mode='lines+markers',
                name=emotion,
                line=dict(color=EMOTION_COLORS[emotion], width=2),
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
        paper_bgcolor='transparent',
        plot_bgcolor='transparent',
        xaxis=dict(
            gridcolor=DESIGN_TOKENS['border'],
            color=DESIGN_TOKENS['muted']
        ),
        yaxis=dict(
            gridcolor=DESIGN_TOKENS['border'],
            color=DESIGN_TOKENS['muted']
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font={'color': DESIGN_TOKENS['text']}
        ),
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig

def create_tweet_card(tweet_data: Dict[str, Any]) -> None:
    """Create a CRAWL-style tweet card"""
    
    with st.container():
        st.markdown(f"""
        <div style="
            background-color: {DESIGN_TOKENS['surface']};
            border: 1px solid {DESIGN_TOKENS['border']};
            border-radius: {DESIGN_TOKENS['radius']};
            padding: {DESIGN_TOKENS['spacing']['md']};
            margin: {DESIGN_TOKENS['spacing']['sm']} 0;
            box-shadow: {DESIGN_TOKENS['shadow']};
        ">
            <div style="display: flex; justify-content: space-between; align-items: start; margin-bottom: {DESIGN_TOKENS['spacing']['sm']};">
                <div>
                    <strong style="color: {DESIGN_TOKENS['text']};">Tweet</strong>
                    <div style="color: {DESIGN_TOKENS['muted']}; font-size: {DESIGN_TOKENS['font']['sizes']['small']};">
                        {tweet_data.get('created_at', 'Unknown time')}
                    </div>
                </div>
                <div>
                    {create_emotion_chip(tweet_data.get('emotion', 'unknown'), tweet_data.get('emotion_score'))}
                    {create_sentiment_indicator(tweet_data.get('sentiment', 'neutral'), tweet_data.get('sentiment_score'))}
                </div>
            </div>
            <div style="color: {DESIGN_TOKENS['text']}; margin-bottom: {DESIGN_TOKENS['spacing']['sm']};">
                {tweet_data.get('text', 'No text available')}
            </div>
            <div style="display: flex; gap: {DESIGN_TOKENS['spacing']['md']}; color: {DESIGN_TOKENS['muted']}; font-size: {DESIGN_TOKENS['font']['sizes']['small']};">
                <span>❤️ {tweet_data.get('likes', 0)}</span>
                <span>🔄 {tweet_data.get('retweets', 0)}</span>
                <span>💬 {tweet_data.get('replies', 0)}</span>
                <span>📊 {tweet_data.get('engagement', 0)}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

def create_empty_state(message: str, example_query: str = "#COP29") -> None:
    """Create CRAWL-style empty state"""
    
    st.markdown(f"""
    <div style="
        text-align: center;
        padding: {DESIGN_TOKENS['spacing']['xxl']};
        color: {DESIGN_TOKENS['muted']};
    ">
        <div style="font-size: {DESIGN_TOKENS['font']['sizes']['h2']}; margin-bottom: {DESIGN_TOKENS['spacing']['md']};">
            {message}
        </div>
        <div style="margin-bottom: {DESIGN_TOKENS['spacing']['lg']};">
            Try searching for: <strong>{example_query}</strong>
        </div>
        <div style="
            display: inline-block;
            background-color: {DESIGN_TOKENS['surface']};
            border: 1px solid {DESIGN_TOKENS['border']};
            border-radius: {DESIGN_TOKENS['radius']};
            padding: {DESIGN_TOKENS['spacing']['sm']} {DESIGN_TOKENS['spacing']['md']};
            color: {DESIGN_TOKENS['primary']};
            cursor: pointer;
        " onclick="document.querySelector('input[placeholder*=\"keyword\"]').value='{example_query}'">
            {example_query}
        </div>
    </div>
    """, unsafe_allow_html=True)

def create_loading_state() -> None:
    """Create CRAWL-style loading state"""
    
    st.markdown(f"""
    <div style="padding: {DESIGN_TOKENS['spacing']['lg']};">
        {create_loading_skeleton("100%", "40px")}
        {create_loading_skeleton("80%", "20px")}
        {create_loading_skeleton("60%", "20px")}
        {create_loading_skeleton("100%", "200px")}
    </div>
    """, unsafe_allow_html=True)

def create_status_badge(status: str, message: str) -> None:
    """Create CRAWL-style status badge"""
    
    color_map = {
        "success": DESIGN_TOKENS['success'],
        "error": DESIGN_TOKENS['danger'],
        "warning": DESIGN_TOKENS['warn'],
        "info": DESIGN_TOKENS['info']
    }
    
    color = color_map.get(status.lower(), DESIGN_TOKENS['muted'])
    
    st.markdown(f"""
    <div style="
        background-color: {color}20;
        border: 1px solid {color};
        border-radius: {DESIGN_TOKENS['radius']};
        padding: {DESIGN_TOKENS['spacing']['sm']} {DESIGN_TOKENS['spacing']['md']};
        color: {color};
        margin: {DESIGN_TOKENS['spacing']['sm']} 0;
        font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
    ">
        {message}
    </div>
    """, unsafe_allow_html=True)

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

def sentiment_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Safely compute sentiment distribution"""
    if "sentiment" not in df.columns or df.empty:
        return pd.DataFrame({"label": [], "pct": []})
    s = df["sentiment"].value_counts(normalize=True)
    return s.rename_axis("label").reset_index(name="pct")

def emotion_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Safely compute emotion distribution"""
    if "emotion" not in df.columns or df.empty:
        return pd.DataFrame({"label": [], "pct": []})
    e = df["emotion"].value_counts(normalize=True)
    return e.rename_axis("label").reset_index(name="pct")
