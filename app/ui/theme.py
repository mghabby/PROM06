"""
CRAWL Design System
Dark theme with emotion-aware color palette and design tokens
"""

import streamlit as st

# CRAWL Design Tokens
DESIGN_TOKENS = {
    # Color Palette (Dark UI by default)
    "bg": "#0E1117",           # Charcoal background
    "surface": "#161B22",      # Card/surface background
    "border": "#262B33",       # Border color
    "text": "#E6E8EB",         # Primary text
    "muted": "#9AA4B2",        # Secondary text
    "primary": "#00B4D8",      # Brand accent
    
    # Emotion Colors (solid fills, 70% opacity for areas, 100% for tags/points)
    "emo_joy": "#FFD166",
    "emo_anger": "#EF476F", 
    "emo_sadness": "#118AB2",
    "emo_fear": "#6A4C93",
    "emo_surprise": "#06D6A0",
    "emo_neutral": "#9AA4B2",
    
    # Semantic Colors
    "info": "#60A5FA",
    "success": "#34D399", 
    "warn": "#FBBF24",
    "danger": "#F87171",
    
    # Spacing (4px baseline)
    "spacing": {
        "xxs": "4px",
        "xs": "8px", 
        "sm": "12px",
        "md": "16px",
        "lg": "24px",
        "xl": "32px",
        "xxl": "40px"
    },
    
    # Typography
    "font": {
        "family": "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "sizes": {
            "h1": "28px",
            "h2": "24px", 
            "h3": "20px",
            "body": "16px",
            "small": "14px",
            "meta": "12px"
        },
        "weights": {
            "normal": "400",
            "medium": "500", 
            "semibold": "600"
        }
    },
    
    # Shape & Elevation
    "radius": "8px",
    "shadow": "0 1px 2px rgba(0,0,0,.2), 0 0 0 1px rgba(255,255,255,.03)"
}

# Emotion Color Mapping
EMOTION_COLORS = {
    "joy": DESIGN_TOKENS["emo_joy"],
    "anger": DESIGN_TOKENS["emo_anger"],
    "sadness": DESIGN_TOKENS["emo_sadness"], 
    "fear": DESIGN_TOKENS["emo_fear"],
    "surprise": DESIGN_TOKENS["emo_surprise"],
    "neutral": DESIGN_TOKENS["emo_neutral"],
    "love": "#FF69B4",      # Extended emotions
    "excitement": "#FF4500",
    "gratitude": "#32CD32",
    "optimism": "#FFA500",
    "nervousness": "#9370DB",
    "disappointment": "#708090",
    "unknown": DESIGN_TOKENS["muted"]
}

# Sentiment Colors
SENTIMENT_COLORS = {
    "positive": DESIGN_TOKENS["success"],
    "negative": DESIGN_TOKENS["danger"], 
    "neutral": DESIGN_TOKENS["emo_neutral"]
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
    
    # CRAWL CSS with design tokens
    st.markdown(f"""
    <style>
    /* CRAWL Design System - Dark Theme */
    :root {{
        --bg: {DESIGN_TOKENS['bg']};
        --surface: {DESIGN_TOKENS['surface']};
        --border: {DESIGN_TOKENS['border']};
        --text: {DESIGN_TOKENS['text']};
        --muted: {DESIGN_TOKENS['muted']};
        --primary: {DESIGN_TOKENS['primary']};
        --radius: {DESIGN_TOKENS['radius']};
        --shadow: {DESIGN_TOKENS['shadow']};
        
        /* Emotion colors */
        --emo-joy: {DESIGN_TOKENS['emo_joy']};
        --emo-anger: {DESIGN_TOKENS['emo_anger']};
        --emo-sadness: {DESIGN_TOKENS['emo_sadness']};
        --emo-fear: {DESIGN_TOKENS['emo_fear']};
        --emo-surprise: {DESIGN_TOKENS['emo_surprise']};
        --emo-neutral: {DESIGN_TOKENS['emo_neutral']};
        
        /* Semantic colors */
        --info: {DESIGN_TOKENS['info']};
        --success: {DESIGN_TOKENS['success']};
        --warn: {DESIGN_TOKENS['warn']};
        --danger: {DESIGN_TOKENS['danger']};
    }}
    
    /* Base styling */
    .stApp {{
        background-color: var(--bg);
        color: var(--text);
        font-family: {DESIGN_TOKENS['font']['family']};
        font-size: {DESIGN_TOKENS['font']['sizes']['body']};
        line-height: 1.5;
    }}
    
    /* Typography */
    h1 {{
        font-size: {DESIGN_TOKENS['font']['sizes']['h1']};
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
        line-height: 1.2;
        color: var(--text);
        margin-bottom: {DESIGN_TOKENS['spacing']['md']};
    }}
    
    h2 {{
        font-size: {DESIGN_TOKENS['font']['sizes']['h2']};
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
        line-height: 1.25;
        color: var(--text);
        margin-bottom: {DESIGN_TOKENS['spacing']['sm']};
    }}
    
    h3 {{
        font-size: {DESIGN_TOKENS['font']['sizes']['h3']};
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
        line-height: 1.3;
        color: var(--text);
        margin-bottom: {DESIGN_TOKENS['spacing']['sm']};
    }}
    
    /* Sidebar */
    .css-1d391kg {{
        background-color: var(--surface);
        border-right: 1px solid var(--border);
    }}
    
    /* Cards and containers */
    .stMetric {{
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        padding: {DESIGN_TOKENS['spacing']['lg']};
        box-shadow: var(--shadow);
    }}
    
    .stMetric > div {{
        color: var(--text);
    }}
    
    .stMetric > div > div {{
        color: var(--text);
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
    }}
    
    /* Charts */
    .js-plotly-plot {{
        background-color: transparent;
    }}
    
    /* Data tables */
    .stDataFrame {{
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius);
    }}
    
    /* Buttons */
    .stButton > button {{
        background-color: var(--primary);
        color: var(--bg);
        border-radius: var(--radius);
        border: none;
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
        height: 40px;
        padding: 0 {DESIGN_TOKENS['spacing']['sm']};
        transition: all 0.2s ease;
    }}
    
    .stButton > button:hover {{
        background-color: var(--primary);
        opacity: 0.9;
        transform: translateY(-1px);
    }}
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select,
    .stSlider > div > div > div > div {{
        background-color: var(--surface);
        color: var(--text);
        border: 1px solid var(--border);
        border-radius: var(--radius);
        height: 40px;
    }}
    
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus {{
        border-color: var(--primary);
        box-shadow: 0 0 0 2px rgba(0, 180, 216, 0.2);
    }}
    
    /* Sliders */
    .stSlider > div > div > div > div {{
        background-color: var(--primary);
    }}
    
    /* Tabs */
    .stTabs > div > div > div > div {{
        background-color: var(--surface);
        color: var(--text);
        border-radius: var(--radius);
        border: 1px solid var(--border);
    }}
    
    .stTabs > div > div > div > div[aria-selected="true"] {{
        background-color: var(--primary);
        color: var(--bg);
    }}
    
    /* Status boxes */
    .stSuccess {{
        background-color: rgba(52, 211, 153, 0.1);
        border: 1px solid var(--success);
        border-radius: var(--radius);
        color: var(--success);
    }}
    
    .stInfo {{
        background-color: rgba(96, 165, 250, 0.1);
        border: 1px solid var(--info);
        border-radius: var(--radius);
        color: var(--info);
    }}
    
    .stWarning {{
        background-color: rgba(251, 191, 36, 0.1);
        border: 1px solid var(--warn);
        border-radius: var(--radius);
        color: var(--warn);
    }}
    
    .stError {{
        background-color: rgba(248, 113, 113, 0.1);
        border: 1px solid var(--danger);
        border-radius: var(--radius);
        color: var(--danger);
    }}
    
    /* Emotion chips */
    .emotion-chip {{
        display: inline-flex;
        align-items: center;
        padding: {DESIGN_TOKENS['spacing']['xs']} {DESIGN_TOKENS['spacing']['sm']};
        height: 24px;
        border-radius: 9999px;
        font-size: {DESIGN_TOKENS['font']['sizes']['small']};
        font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
        color: var(--bg);
        margin: {DESIGN_TOKENS['spacing']['xxs']};
    }}
    
    /* Sentiment indicators */
    .sentiment-positive {{
        color: var(--success);
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
    }}
    
    .sentiment-negative {{
        color: var(--danger);
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
    }}
    
    .sentiment-neutral {{
        color: var(--emo-neutral);
        font-weight: {DESIGN_TOKENS['font']['weights']['semibold']};
    }}
    
    /* Loading states */
    .loading-skeleton {{
        background: linear-gradient(90deg, var(--surface) 25%, var(--border) 50%, var(--surface) 75%);
        background-size: 200% 100%;
        animation: shimmer 2s infinite;
        border-radius: var(--radius);
        height: 20px;
        margin: {DESIGN_TOKENS['spacing']['sm']} 0;
    }}
    
    @keyframes shimmer {{
        0% {{ background-position: -200% 0; }}
        100% {{ background-position: 200% 0; }}
    }}
    
    /* Responsive design */
    @media (max-width: 640px) {{
        .stApp {{
            padding: {DESIGN_TOKENS['spacing']['sm']};
        }}
        
        h1 {{
            font-size: {DESIGN_TOKENS['font']['sizes']['h2']};
        }}
        
        .stMetric {{
            padding: {DESIGN_TOKENS['spacing']['md']};
        }}
    }}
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
    score_text = f" • {score:.0%}" if score is not None else ""
    
    return f"""
    <span style="
        background-color: {color};
        color: {DESIGN_TOKENS['bg']};
        padding: 4px 8px;
        border-radius: 9999px;
        font-size: {DESIGN_TOKENS['font']['sizes']['small']};
        font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
        margin-right: 4px;
    ">
        {emotion.capitalize()}{score_text}
    </span>
    """

def create_sentiment_indicator(sentiment: str, score: float = None) -> str:
    """Create HTML for sentiment indicator"""
    color = get_sentiment_color(sentiment)
    score_text = f" • {score:.0%}" if score is not None else ""
    
    return f"""
    <span style="
        background-color: {color};
        color: {DESIGN_TOKENS['bg']};
        padding: 4px 8px;
        border-radius: 9999px;
        font-size: {DESIGN_TOKENS['font']['sizes']['small']};
        font-weight: {DESIGN_TOKENS['font']['weights']['medium']};
        margin-right: 4px;
    ">
        {sentiment.upper()}{score_text}
    </span>
    """

def create_loading_skeleton(width: str = "100%", height: str = "20px") -> str:
    """Create loading skeleton HTML"""
    return f"""
    <div class="loading-skeleton" style="width: {width}; height: {height};"></div>
    """

def get_design_token(token_path: str) -> str:
    """Get design token value by path (e.g., 'spacing.md' or 'font.sizes.h1')"""
    keys = token_path.split('.')
    value = DESIGN_TOKENS
    for key in keys:
        value = value[key]
    return value