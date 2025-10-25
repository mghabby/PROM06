"""
User interface module for Streamlit dashboard components
"""

# from .dashboard import main
# Import specific components to avoid wildcard imports
from .components import (
    create_content_analysis_metrics,
    create_engagement_chart,
    create_error_message,
    create_footer,
    create_header,
    create_hashtag_chart,
    create_hourly_chart,
    create_info_message,
    create_language_chart,
    create_search_controls,
    create_sentiment_pie_chart,
    create_sidebar_header,
    create_success_message,
    create_summary_metrics,
    create_tweet_feed,
    create_tweets_timeline_chart,
    create_warning_message,
    create_weekday_chart,
)
from .tabs import (
    about_ethics_tab,
    map_tab,
    model_insights_tab,
    overview_tab,
    tweet_feed_tab,
)

__all__ = []
