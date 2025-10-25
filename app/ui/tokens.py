"""
CRAWL Design Tokens
Single source of truth for all design tokens - no other imports
"""

DESIGN_TOKENS = {
    # Color Palette (Dark UI by default)
    "bg": "#0E1117",           # Charcoal background
    "surface": "#161B22",      # Card/surface background
    "border": "#262B33",       # Border color
    "text": "#E6E8EB",         # Primary text
    "muted": "#9AA4B2",        # Secondary text
    "primary": "#00B4D8",      # Brand accent
    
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
    "shadow": "0 1px 2px rgba(0,0,0,.2), 0 0 0 1px rgba(255,255,255,.03)",
    
    # Emotion Colors Palette - MUST EXIST
    "emotion_colors": {
        "joy": "#FFD166",
        "anger": "#EF476F", 
        "sadness": "#118AB2",
        "fear": "#6A4C93",
        "surprise": "#06D6A0",
        "neutral": "#9AA4B2",
        "love": "#FF69B4",
        "excitement": "#FF4500",
        "gratitude": "#32CD32",
        "optimism": "#FFA500",
        "nervousness": "#9370DB",
        "disappointment": "#708090",
        "admiration": "#22C55E",
        "approval": "#14B8A6",
        "curiosity": "#8B5CF6",
        "confusion": "#F59E0B",
        "disgust": "#DC2626",
        "embarrassment": "#EC4899",
        "fear": "#6A4C93",
        "grief": "#7C3AED",
        "nervousness": "#9370DB",
        "pride": "#059669",
        "realization": "#0891B2",
        "relief": "#16A34A",
        "remorse": "#DC2626",
        "unknown": "#9AA4B2"
    },
    
    # Sentiment Colors Palette - MUST EXIST
    "sentiment_colors": {
        "positive": "#34D399",
        "negative": "#F87171", 
        "neutral": "#9AA4B2"
    }
}
