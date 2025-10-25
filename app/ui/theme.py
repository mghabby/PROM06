"""
CRAWL Theme Configuration
Dark theme with emotion-aware color palette
"""

import streamlit as st

# CRAWL Emotion Palette
EMOTION_COLORS = {
    # Core emotions
    "joy": "#FFD700",      # Gold
    "sadness": "#4169E1",  # Royal Blue
    "anger": "#DC143C",    # Crimson
    "fear": "#8B0000",     # Dark Red
    "surprise": "#FF6347", # Tomato
    "disgust": "#228B22",  # Forest Green
    
    # Extended emotions
    "love": "#FF69B4",     # Hot Pink
    "excitement": "#FF4500", # Orange Red
    "gratitude": "#32CD32",  # Lime Green
    "optimism": "#FFA500",   # Orange
    "nervousness": "#9370DB", # Medium Purple
    "disappointment": "#708090", # Slate Gray
    
    # Neutral
    "neutral": "#C0C0C0",  # Silver
    "unknown": "#808080"   # Gray
}

# Sentiment Colors
SENTIMENT_COLORS = {
    "positive": "#32CD32",  # Lime Green
    "negative": "#DC143C",  # Crimson
    "neutral": "#C0C0C0"    # Silver
}

def apply_theme():
    """Apply CRAWL theme configuration"""
    
    # Set page config
    st.set_page_config(
        page_title="Emotion-Aware NLP Dashboard",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS for dark theme
    st.markdown("""
    <style>
    /* Dark theme base */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Sidebar */
    .css-1d391kg {
        background-color: #262730;
    }
    
    /* Cards and containers */
    .stMetric {
        background-color: #262730;
        border: 1px solid #3A3A3A;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Charts */
    .js-plotly-plot {
        background-color: #262730;
    }
    
    /* Data tables */
    .stDataFrame {
        background-color: #262730;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #FF6B6B;
        color: white;
        border-radius: 6px;
        border: none;
        font-weight: 600;
    }
    
    .stButton > button:hover {
        background-color: #FF5252;
    }
    
    /* Input fields */
    .stTextInput > div > div > input {
        background-color: #262730;
        color: #FAFAFA;
        border: 1px solid #3A3A3A;
    }
    
    /* Select boxes */
    .stSelectbox > div > div > select {
        background-color: #262730;
        color: #FAFAFA;
    }
    
    /* Sliders */
    .stSlider > div > div > div > div {
        background-color: #FF6B6B;
    }
    
    /* Tabs */
    .stTabs > div > div > div > div {
        background-color: #262730;
        color: #FAFAFA;
    }
    
    /* Success/Info/Warning boxes */
    .stSuccess {
        background-color: #1E3A1E;
        border: 1px solid #32CD32;
    }
    
    .stInfo {
        background-color: #1E3A3A;
        border: 1px solid #4169E1;
    }
    
    .stWarning {
        background-color: #3A1E1E;
        border: 1px solid #DC143C;
    }
    
    /* Emotion chips */
    .emotion-chip {
        display: inline-block;
        padding: 0.25rem 0.5rem;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
        margin: 0.1rem;
    }
    
    /* Sentiment indicators */
    .sentiment-positive {
        color: #32CD32;
        font-weight: 600;
    }
    
    .sentiment-negative {
        color: #DC143C;
        font-weight: 600;
    }
    
    .sentiment-neutral {
        color: #C0C0C0;
        font-weight: 600;
    }
    </style>
    """, unsafe_allow_html=True)

def get_emotion_color(emotion: str) -> str:
    """Get color for emotion"""
    return EMOTION_COLORS.get(emotion.lower(), EMOTION_COLORS["unknown"])

def get_sentiment_color(sentiment: str) -> str:
    """Get color for sentiment"""
    return SENTIMENT_COLORS.get(sentiment.lower(), SENTIMENT_COLORS["neutral"])

def create_emotion_chip(emotion: str, score: float = None) -> str:
    """Create HTML for emotion chip"""
    color = get_emotion_color(emotion)
    score_text = f" ({score:.2f})" if score is not None else ""
    
    return f"""
    <span class="emotion-chip" style="background-color: {color}; color: white;">
        {emotion}{score_text}
    </span>
    """

def create_sentiment_indicator(sentiment: str, score: float = None) -> str:
    """Create HTML for sentiment indicator"""
    color = get_sentiment_color(sentiment)
    score_text = f" ({score:.2f})" if score is not None else ""
    
    return f"""
    <span class="sentiment-{sentiment.lower()}" style="color: {color};">
        {sentiment.upper()}{score_text}
    </span>
    """
